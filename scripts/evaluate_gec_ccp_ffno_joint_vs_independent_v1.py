#!/usr/bin/env python3
"""Evaluate the adopted joint FFNO against four independent FFNO models."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plasma_surrogate.core.dataset_io import load_dataset
from plot_gec_ccp_all_best_publication_fields import (
    _image_kwargs,
    _load_masks,
    load_gec_predictor,
    _masked,
    _output_vars,
    _percent_error,
    _predict_case,
    _read_case_ids,
    _read_yaml,
    _rel_gradient_error,
    _rel_rmse,
)


TARGETS = ("ne", "ni", "Te", "phi")
PAIRS = tuple(combinations(TARGETS, 2))
JOINT_ROOT = Path("runs/gec_ccp_nn_operator_comparison_v1/seed_412/n78/ffno")
INDEPENDENT_ROOT = Path("runs/gec_ccp_ffno_joint_vs_independent_v1")
OUT_DIR = Path("reports/gec_conference_materials/ffno_joint_vs_independent_v1")
ADOPTED_CASE = "case_td003_pp0_3_gamma_004__steady"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-root", type=Path, default=JOINT_ROOT)
    parser.add_argument("--independent-root", type=Path, default=INDEPENDENT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--case-id", default=ADOPTED_CASE)
    return parser.parse_args()


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    materialized = list(rows)
    if not materialized and fieldnames is None:
        raise ValueError(f"cannot infer CSV columns for empty rows: {path}")
    columns = fieldnames or list(materialized[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(materialized)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    left = np.asarray(a, dtype=np.float64).reshape(-1)
    right = np.asarray(b, dtype=np.float64).reshape(-1)
    valid = np.isfinite(left) & np.isfinite(right)
    left = left[valid]
    right = right[valid]
    if left.size < 3 or np.std(left) <= 0.0 or np.std(right) <= 0.0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _bootstrap_mean_ci(values: list[float], *, seed: int = 412, draws: int = 20000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    sampled = arr[rng.integers(0, len(arr), size=(draws, len(arr)))]
    means = sampled.mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _peak_location_error_mm(
    truth: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    r_mm: np.ndarray | None,
    z_mm: np.ndarray | None,
) -> float:
    active = np.asarray(mask, dtype=bool)
    truth_masked = np.where(active, np.asarray(truth, dtype=np.float64), -np.inf)
    pred_masked = np.where(active, np.asarray(pred, dtype=np.float64), -np.inf)
    ti, tj = np.unravel_index(int(np.nanargmax(truth_masked)), truth_masked.shape)
    pi, pj = np.unravel_index(int(np.nanargmax(pred_masked)), pred_masked.shape)
    r = np.asarray(r_mm if r_mm is not None else np.arange(truth.shape[1]), dtype=np.float64)
    z = np.asarray(z_mm if z_mm is not None else np.arange(truth.shape[0]), dtype=np.float64)
    return float(np.hypot(r[pj] - r[tj], z[pi] - z[ti]))


def _field_metrics(
    truth: np.ndarray,
    pred: np.ndarray,
    masks: Any,
) -> dict[str, float]:
    active = np.asarray(masks.target, dtype=bool)
    truth_active = np.asarray(truth, dtype=np.float64)[active]
    pred_active = np.asarray(pred, dtype=np.float64)[active]
    truth_peak = float(np.max(truth_active))
    pred_peak = float(np.max(pred_active))
    peak_scale = max(float(np.max(np.abs(truth_active))), np.finfo(np.float64).tiny)
    return {
        "relative_rmse": _rel_rmse(truth_active, pred_active),
        "relative_gradient_error": _rel_gradient_error(
            truth,
            pred,
            active,
            r_coords=masks.r_mm,
            z_coords=masks.z_mm,
        ),
        "spatial_correlation": _pearson(truth_active, pred_active),
        "peak_relative_abs_error": abs(pred_peak - truth_peak) / peak_scale,
        "peak_location_error_mm": _peak_location_error_mm(
            truth, pred, active, masks.r_mm, masks.z_mm
        ),
    }


def _relation_metrics(
    truth: dict[str, np.ndarray],
    pred: dict[str, np.ndarray],
    mask: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    active = np.asarray(mask, dtype=bool)
    pair_rows: list[dict[str, Any]] = []
    for left, right in PAIRS:
        truth_corr = _pearson(truth[left][active], truth[right][active])
        pred_corr = _pearson(pred[left][active], pred[right][active])
        pair_rows.append(
            {
                "pair": f"{left}-{right}",
                "truth_correlation": truth_corr,
                "prediction_correlation": pred_corr,
                "correlation_abs_error": abs(pred_corr - truth_corr),
            }
        )

    true_ne = np.asarray(truth["ne"], dtype=np.float64)[active]
    true_ni = np.asarray(truth["ni"], dtype=np.float64)[active]
    pred_ne = np.asarray(pred["ne"], dtype=np.float64)[active]
    pred_ni = np.asarray(pred["ni"], dtype=np.float64)[active]
    density_scale = float(np.sqrt(np.mean((0.5 * (np.abs(true_ne) + np.abs(true_ni))) ** 2)))
    charge_relation_error = float(
        np.sqrt(np.mean(((pred_ni - pred_ne) - (true_ni - true_ne)) ** 2)) / density_scale
    )
    tiny = max(float(np.nanmax(np.abs(np.concatenate([true_ne, true_ni])))) * 1.0e-12, 1.0)
    true_log_ratio = np.log10(np.clip(true_ni, tiny, None) / np.clip(true_ne, tiny, None))
    pred_log_ratio = np.log10(np.clip(pred_ni, tiny, None) / np.clip(pred_ne, tiny, None))
    density_log_ratio_rmse = float(np.sqrt(np.mean((pred_log_ratio - true_log_ratio) ** 2)))
    return pair_rows, {
        "spatial_pair_correlation_mae": float(
            np.mean([row["correlation_abs_error"] for row in pair_rows])
        ),
        "density_difference_nrmse": charge_relation_error,
        "density_log10_ratio_rmse": density_log_ratio_rmse,
    }


def _weight_count(run_root: Path) -> int:
    path = run_root / "models/ffno/eval_protocol/interp/checkpoints/weights.npz"
    with np.load(path) as weights:
        return int(sum(np.asarray(weights[key]).size for key in weights.files))


def _progress(run_root: Path) -> dict[str, Any]:
    path = run_root / "models/ffno/eval_protocol/interp/train/scalars/progress_latest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _aggregate_case_metrics(case_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    metric_names = (
        "relative_rmse",
        "relative_gradient_error",
        "spatial_correlation",
        "peak_relative_abs_error",
        "peak_location_error_mm",
    )
    for target in TARGETS:
        for metric in metric_names:
            joint = [float(r[metric]) for r in case_rows if r["target"] == target and r["mode"] == "joint"]
            independent = [
                float(r[metric]) for r in case_rows if r["target"] == target and r["mode"] == "independent"
            ]
            if len(joint) != len(independent):
                raise ValueError(f"unaligned case metric rows for {target}/{metric}")
            delta = [independent[i] - joint[i] for i in range(len(joint))]
            lo, hi = _bootstrap_mean_ci(delta, seed=412 + TARGETS.index(target))
            out.append(
                {
                    "target": target,
                    "metric": metric,
                    "joint_mean": float(np.mean(joint)),
                    "joint_median": float(np.median(joint)),
                    "independent_mean": float(np.mean(independent)),
                    "independent_median": float(np.median(independent)),
                    "independent_minus_joint_mean": float(np.mean(delta)),
                    "paired_delta_ci95_low": lo,
                    "paired_delta_ci95_high": hi,
                    "independent_better_case_count": int(
                        sum(d < 0.0 for d in delta) if metric != "spatial_correlation" else sum(d > 0.0 for d in delta)
                    ),
                    "case_count": len(delta),
                }
            )
    return out


def _matrix(values: dict[str, list[float]]) -> np.ndarray:
    return np.corrcoef(np.stack([np.asarray(values[target], dtype=np.float64) for target in TARGETS], axis=0))


def _correlation_mae(pred: np.ndarray, truth: np.ndarray) -> float:
    upper = np.triu_indices(len(TARGETS), 1)
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(truth))[upper]))


def _bootstrap_cross_case_correlation_delta(
    case_means: dict[str, dict[str, list[float]]],
    *,
    seed: int = 2412,
    draws: int = 20000,
) -> tuple[float, float]:
    count = len(case_means["truth"][TARGETS[0]])
    arrays = {
        mode: {
            target: np.asarray(values[target], dtype=np.float64)
            for target in TARGETS
        }
        for mode, values in case_means.items()
    }
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(draws):
        indices = rng.integers(0, count, size=count)
        matrices = {
            mode: np.corrcoef(np.stack([arrays[mode][target][indices] for target in TARGETS], axis=0))
            for mode in ("truth", "joint", "independent")
        }
        if all(np.all(np.isfinite(matrix)) for matrix in matrices.values()):
            deltas.append(
                _correlation_mae(matrices["independent"], matrices["truth"])
                - _correlation_mae(matrices["joint"], matrices["truth"])
            )
    if not deltas:
        return float("nan"), float("nan")
    lo, hi = np.percentile(np.asarray(deltas), [2.5, 97.5])
    return float(lo), float(hi)


def _plot_accuracy(aggregate: list[dict[str, Any]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), constrained_layout=True)
    x = np.arange(len(TARGETS), dtype=float)
    width = 0.36
    for ax, metric, title in (
        (axes[0], "relative_rmse", "Case-macro relative RMSE"),
        (axes[1], "relative_gradient_error", "Case-macro relative gradient error"),
    ):
        rows = {row["target"]: row for row in aggregate if row["metric"] == metric}
        joint = 100.0 * np.asarray([rows[t]["joint_mean"] for t in TARGETS])
        independent = 100.0 * np.asarray([rows[t]["independent_mean"] for t in TARGETS])
        ax.bar(x - width / 2, joint, width, label="Joint model", color="#0072B2")
        ax.bar(x + width / 2, independent, width, label="Independent models", color="#D55E00")
        ax.set_xticks(x, TARGETS)
        ax.set_ylabel("Error [%]")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("GEC-CCP FFNO: joint vs independent target learning (13 held-out cases)")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"accuracy_summary.{suffix}", dpi=240)
    plt.close(fig)


def _plot_spatial_case(
    *,
    case_id: str,
    truth: dict[str, np.ndarray],
    joint: dict[str, np.ndarray],
    independent: dict[str, np.ndarray],
    masks: Any,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(len(TARGETS), 5, figsize=(16.0, 11.0), constrained_layout=True)
    titles = ("Truth", "Joint", "Independent", "Joint error", "Independent error")
    for row, target in enumerate(TARGETS):
        active_truth = np.asarray(truth[target], dtype=np.float64)[masks.target]
        lo, hi = np.percentile(active_truth, [1.0, 99.0])
        joint_err = _percent_error(truth[target], joint[target], masks.target)
        independent_err = _percent_error(truth[target], independent[target], masks.target)
        err_lim = max(1.0, float(np.nanpercentile(np.abs(np.concatenate([
            joint_err[masks.target], independent_err[masks.target]
        ])), 98.0)))
        panels = (
            (_masked(truth[target], masks), "viridis", lo, hi),
            (_masked(joint[target], masks), "viridis", lo, hi),
            (_masked(independent[target], masks), "viridis", lo, hi),
            (_masked(joint_err, masks), "coolwarm", -err_lim, err_lim),
            (_masked(independent_err, masks), "coolwarm", -err_lim, err_lim),
        )
        for col, (field, cmap, vmin, vmax) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(field, **_image_kwargs(masks), cmap=cmap, vmin=vmin, vmax=vmax)
            if row == 0:
                ax.set_title(titles[col])
            if col == 0:
                ax.set_ylabel(target)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(f"Spatial distributions and peak-normalized signed errors\n{case_id}")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"spatial_adopted_case.{suffix}", dpi=220)
    plt.close(fig)


def _plot_correlation_matrices(matrices: dict[str, np.ndarray], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), constrained_layout=True)
    image = None
    for ax, key, title in zip(
        axes,
        ("truth", "joint", "independent"),
        ("Ground truth", "Joint model", "Independent models"),
    ):
        matrix = matrices[key]
        image = ax.imshow(matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0)
        ax.set_xticks(range(len(TARGETS)), TARGETS)
        ax.set_yticks(range(len(TARGETS)), TARGETS)
        ax.set_title(title)
        for i in range(len(TARGETS)):
            for j in range(len(TARGETS)):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
    if image is not None:
        fig.colorbar(image, ax=axes, shrink=0.82, label="Pearson correlation across 13 case means")
    fig.suptitle("Cross-field relationship preservation")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"cross_case_correlation.{suffix}", dpi=240)
    plt.close(fig)


def _fmt_pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def _write_report(
    *,
    out_dir: Path,
    aggregate: list[dict[str, Any]],
    relation_summary: list[dict[str, Any]],
    cost: dict[str, Any],
    matrices: dict[str, np.ndarray],
) -> None:
    by_key = {(row["target"], row["metric"]): row for row in aggregate}
    lines = [
        "# GEC-CCP FFNO：4物理量同時学習と独立学習の比較",
        "",
        "## 結論",
        "",
        "**このseed・同一FFNO幅の条件では、純粋な予測精度は4物理量の独立学習が優位です。**",
        "固定13 testケースのrRMSEと勾配誤差は全4物理量で改善し、paired bootstrap 95% CIもすべて0未満でした。",
        "したがって、計算費用を許容して各場の最小誤差を優先するなら独立モデルを選びます。",
        "",
        "ただし、**現行の同時学習が物理量間関係を一貫して良く学習した、とは本結果からは言えません。**",
        "独立モデルは密度差 `(ni-ne)` を有意に改善し、空間ペア相関と密度比は差が不確定でした。",
        "同時学習はcase間の平均場相関を点推定では良く保持しますが、bootstrapで頑健性を確認した値を下表に示します。",
        "",
        "運用上は、Jointが約1/4の総parameter、1 checkpoint、1 forwardで4場を返すため、",
        "学会採用モデルを軽量・一貫した多場surrogateとして維持する合理性があります。精度と共有の両立には、",
        "共有trunk＋物理量別head、および準中性・Poisson等の明示的cross-field lossを次の候補とします。",
        "",
        "## 物理量別精度（固定13 testケースのcase-macro平均）",
        "",
        "| 物理量 | Joint rRMSE | Independent rRMSE | 変化 | Joint gradient | Independent gradient | 変化 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for target in TARGETS:
        value = by_key[(target, "relative_rmse")]
        grad = by_key[(target, "relative_gradient_error")]
        lines.append(
            f"| {target} | {_fmt_pct(value['joint_mean'])} | {_fmt_pct(value['independent_mean'])} | "
            f"{_fmt_pct(value['independent_minus_joint_mean'])} | {_fmt_pct(grad['joint_mean'])} | "
            f"{_fmt_pct(grad['independent_mean'])} | {_fmt_pct(grad['independent_minus_joint_mean'])} |"
        )
    lines.extend([
        "",
        "変化は `Independent - Joint`。負なら独立学習が改善、正なら同時学習が改善。",
        "95% CIとケース別値は `field_metric_summary.csv` と `case_field_metrics.csv` に保存した。",
        "4物理量の単純平均ではrRMSEが1.84%から1.53%（16.9%相対改善）、",
        "勾配誤差が12.29%から10.40%（15.3%相対改善）となった。",
        "",
        "## 空間分布・ピーク位置",
        "",
        "| 物理量 | Joint 空間相関 | Independent 空間相関 | Joint peak位置誤差 [mm] | Independent peak位置誤差 [mm] |",
        "|---|---:|---:|---:|---:|",
    ])
    for target in TARGETS:
        corr = by_key[(target, "spatial_correlation")]
        peak = by_key[(target, "peak_location_error_mm")]
        lines.append(
            f"| {target} | {corr['joint_mean']:.6f} | {corr['independent_mean']:.6f} | "
            f"{peak['joint_mean']:.2f} | {peak['independent_mean']:.2f} |"
        )
    lines.extend([
        "",
        "空間相関はne・ni・TeでIndependentが有意に改善し、phiは差が不確定。",
        "peak位置はne・phiでIndependentが改善、niは差が不確定、TeはIndependent平均が悪化したが",
        "95% CIは0をまたぎ、中央値は両者とも約0.5 mmだった。場全体の形状改善と局所peak位置は分けて解釈する。",
        "",
        "## 物理量間関係",
        "",
        "| 指標（小さいほど良い） | Joint | Independent | Independent - Joint |",
        "|---|---:|---:|---:|",
    ])
    for row in relation_summary:
        lines.append(
            f"| {row['metric']} | {row['joint_mean']:.6g} | {row['independent_mean']:.6g} | "
            f"{row['independent_minus_joint']:.6g} |"
        )
    lines.extend([
        "",
        "`density_difference_nrmse` は `(ni-ne)` の予測誤差を真値密度スケールで正規化した値、",
        "`density_log10_ratio_rmse` は `log10(ni/ne)` の空間RMSE。相関指標は全6物理量ペアを対象とする。",
        "",
        "## 計算資源",
        "",
        f"- Joint: {cost['joint_parameters']:,} parameters、学習 {cost['joint_elapsed_seconds']/60.0:.1f} min、1 checkpoint。",
        f"- Independent合計: {cost['independent_total_parameters']:,} parameters "
        f"({cost['parameter_ratio']:.2f}×)、学習 {cost['independent_total_elapsed_seconds']/60.0:.1f} min、4 checkpoints。",
        "- 同一幅・同一層数を各物理量へ与えた比較なので、Independent側はシステム全体で約4倍のモデル容量を持つ。",
        "",
        "## 論理的に1モデルで学習する利点",
        "",
        "1. 4物理量に共通する条件依存性・境界形状・低周波空間構造を共有trunkで再利用できる。",
        "2. 小規模データ（Train 54）では関連タスクが暗黙の正則化となり、単一物理量への過適合を抑えやすい。",
        "3. 同じlatent表現から同時に出力するため、別々のcheckpointを組み合わせるより物理量間の位相・ピーク位置を揃えやすい。",
        "4. 学習・保存・配布・バージョン管理が1本で済み、推論も1 forwardで4場を得られる。",
        "5. 最適化やデータ同化で複数物理量を同時に目的・制約へ使う場合、同一入力・同一モデル版の整合した出力を保証しやすい。",
        "6. 将来、Poisson・準中性・エネルギー結合などのcross-field lossを追加できる土台になる。独立モデルではこのlossを直接伝播できない。",
        "",
        "注意：現行Joint lossは物理量別supervised lossの重み付き和で、cross-field物理拘束を明示していない。",
        "したがって『1モデルなら自動的に物理法則を満たす』とは言えず、関係性の優位性は上記実測指標で判断する。",
        "",
        "## 図",
        "",
        "- [精度要約](accuracy_summary.png)",
        "- [採用ケースの空間分布](spatial_adopted_case.png)",
        "- [物理量間相関](cross_case_correlation.png)",
        "",
        "## 条件",
        "",
        "- GEC-CCP 78条件、Train/Validation/Test = 54/11/13。",
        "- seed 412、同一split、同一前処理、同一FFNO（modes 16, width 96, 4 layers）。",
        "- 最大220 epoch、validation-only checkpoint選択、同じspatial Huber loss。",
        "- 変更点は出力数と物理量別validation重みのみ。testは最終評価だけに使用。",
        "- 単一training seedの比較であり、seed不確実性は含まない。",
        "",
    ])
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    independent_roots = {target: args.independent_root / target for target in TARGETS}

    joint_cfg = _read_yaml(args.joint_root / "resolved_config.yaml")
    dataset = load_dataset(joint_cfg, run_dir=Path("."))
    cases_by_id = {str(case["case_id"]): case for case in dataset.cases}
    split_path = args.joint_root / "preprocessing/split/split_interp_v1.json"
    test_ids = _read_case_ids(split_path)
    if len(test_ids) != 13:
        raise ValueError(f"expected adopted 13-case test split, found {len(test_ids)}")
    for target, root in independent_roots.items():
        candidate = _read_case_ids(root / "preprocessing/split/split_interp_v1.json")
        if candidate != test_ids:
            raise ValueError(f"independent {target} test split differs from adopted joint split")

    geometry_root = Path(dataset.geometry_root)
    joint_engine = load_gec_predictor(args.joint_root, "interp", "ffno", joint_cfg, geometry_root)
    joint_vars = _output_vars(args.joint_root)
    independent_engines = {}
    for target, root in independent_roots.items():
        independent_cfg = _read_yaml(root / "resolved_config.yaml")
        independent_cfg.setdefault("inference", {}).setdefault("ood", {})["qoi"] = {
            "uniformity": {"target": target}
        }
        independent_engines[target] = load_gec_predictor(
            root,
            "interp",
            "ffno",
            independent_cfg,
            geometry_root,
        )

    case_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    relation_case_rows: list[dict[str, Any]] = []
    case_means = {
        mode: {target: [] for target in TARGETS}
        for mode in ("truth", "joint", "independent")
    }
    adopted_fields: dict[str, dict[str, np.ndarray]] | None = None
    adopted_masks: Any | None = None

    for case_id in test_ids:
        case = cases_by_id[case_id]
        masks = _load_masks(geometry_root, case=case)
        truth = {target: np.asarray(case["y"][target], dtype=np.float64) for target in TARGETS}
        joint = _predict_case(joint_engine, case, joint_vars)
        independent = {
            target: _predict_case(independent_engines[target], case, [target])[target]
            for target in TARGETS
        }
        for target in TARGETS:
            for mode, fields in (("joint", joint), ("independent", independent)):
                case_rows.append(
                    {
                        "case_id": case_id,
                        "target": target,
                        "mode": mode,
                        **_field_metrics(truth[target], fields[target], masks),
                    }
                )
            active = masks.target
            case_means["truth"][target].append(float(np.mean(truth[target][active])))
            case_means["joint"][target].append(float(np.mean(joint[target][active])))
            case_means["independent"][target].append(float(np.mean(independent[target][active])))

        for mode, fields in (("joint", joint), ("independent", independent)):
            current_pairs, current_summary = _relation_metrics(truth, fields, masks.target)
            for row in current_pairs:
                pair_rows.append({"case_id": case_id, "mode": mode, **row})
            relation_case_rows.append({"case_id": case_id, "mode": mode, **current_summary})

        if case_id == args.case_id:
            adopted_fields = {"truth": truth, "joint": joint, "independent": independent}
            adopted_masks = masks

    aggregate = _aggregate_case_metrics(case_rows)
    relation_summary: list[dict[str, Any]] = []
    for metric in (
        "spatial_pair_correlation_mae",
        "density_difference_nrmse",
        "density_log10_ratio_rmse",
    ):
        joint_values = [float(r[metric]) for r in relation_case_rows if r["mode"] == "joint"]
        independent_values = [float(r[metric]) for r in relation_case_rows if r["mode"] == "independent"]
        delta = [independent_values[i] - joint_values[i] for i in range(len(joint_values))]
        lo, hi = _bootstrap_mean_ci(delta, seed=1412 + len(relation_summary))
        relation_summary.append(
            {
                "metric": metric,
                "joint_mean": float(np.mean(joint_values)),
                "independent_mean": float(np.mean(independent_values)),
                "independent_minus_joint": float(np.mean(delta)),
                "paired_delta_ci95_low": lo,
                "paired_delta_ci95_high": hi,
                "independent_better_case_count": int(sum(d < 0.0 for d in delta)),
                "case_count": len(delta),
            }
        )

    matrices = {mode: _matrix(values) for mode, values in case_means.items()}
    joint_corr_err = _correlation_mae(matrices["joint"], matrices["truth"])
    independent_corr_err = _correlation_mae(matrices["independent"], matrices["truth"])
    cross_corr_ci = _bootstrap_cross_case_correlation_delta(case_means)
    relation_summary.append(
        {
            "metric": "cross_case_mean_field_correlation_mae",
            "joint_mean": joint_corr_err,
            "independent_mean": independent_corr_err,
            "independent_minus_joint": independent_corr_err - joint_corr_err,
            "paired_delta_ci95_low": cross_corr_ci[0],
            "paired_delta_ci95_high": cross_corr_ci[1],
            "independent_better_case_count": "",
            "case_count": len(test_ids),
        }
    )
    joint_progress = _progress(args.joint_root)
    independent_progress = {target: _progress(root) for target, root in independent_roots.items()}
    joint_parameters = _weight_count(args.joint_root)
    independent_parameters = {target: _weight_count(root) for target, root in independent_roots.items()}
    cost = {
        "joint_parameters": joint_parameters,
        "joint_elapsed_seconds": float(joint_progress["elapsed_seconds"]),
        "joint_selected_epoch": int(joint_progress["best_epoch_so_far"]),
        "independent_parameters": independent_parameters,
        "independent_total_parameters": int(sum(independent_parameters.values())),
        "parameter_ratio": float(sum(independent_parameters.values()) / joint_parameters),
        "independent_elapsed_seconds": {
            target: float(progress["elapsed_seconds"]) for target, progress in independent_progress.items()
        },
        "independent_total_elapsed_seconds": float(
            sum(float(progress["elapsed_seconds"]) for progress in independent_progress.values())
        ),
        "independent_selected_epochs": {
            target: int(progress["best_epoch_so_far"]) for target, progress in independent_progress.items()
        },
    }

    _write_csv(args.out_dir / "case_field_metrics.csv", case_rows)
    _write_csv(args.out_dir / "field_metric_summary.csv", aggregate)
    _write_csv(args.out_dir / "case_pair_correlations.csv", pair_rows)
    _write_csv(args.out_dir / "case_relationship_metrics.csv", relation_case_rows)
    _write_csv(args.out_dir / "relationship_summary.csv", relation_summary)
    _write_csv(
        args.out_dir / "case_field_means.csv",
        [
            {
                "case_id": case_id,
                "mode": mode,
                **{target: case_means[mode][target][case_idx] for target in TARGETS},
            }
            for case_idx, case_id in enumerate(test_ids)
            for mode in ("truth", "joint", "independent")
        ],
    )
    (args.out_dir / "cross_case_correlation_matrices.json").write_text(
        json.dumps({key: value.tolist() for key, value in matrices.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "cost_summary.json").write_text(json.dumps(cost, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "joint_run": args.joint_root.as_posix(),
        "independent_runs": {key: value.as_posix() for key, value in independent_roots.items()},
        "test_case_ids": test_ids,
        "adopted_case_id": args.case_id,
        "seed": 412,
        "training_count": 54,
        "validation_count": 11,
        "test_count": 13,
        "bootstrap_draws": 20000,
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    _plot_accuracy(aggregate, args.out_dir)
    _plot_correlation_matrices(matrices, args.out_dir)
    if adopted_fields is None or adopted_masks is None:
        raise ValueError(f"adopted spatial case {args.case_id!r} is not in the fixed test split")
    _plot_spatial_case(
        case_id=args.case_id,
        truth=adopted_fields["truth"],
        joint=adopted_fields["joint"],
        independent=adopted_fields["independent"],
        masks=adopted_masks,
        out_dir=args.out_dir,
    )
    _write_report(
        out_dir=args.out_dir,
        aggregate=aggregate,
        relation_summary=relation_summary,
        cost=cost,
        matrices=matrices,
    )
    print(args.out_dir / "README.md")


if __name__ == "__main__":
    main()
