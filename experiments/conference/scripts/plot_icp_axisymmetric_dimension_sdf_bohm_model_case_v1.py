"""Plot the formal ICP axisymmetric Dimension--SDF Bohm model case v1.

The figures intentionally follow the earlier ICP conference layout:

* training and validation loss histories with the selected checkpoint, and
* electron-density truth, prediction, and peak-normalized signed error.

Both models use the same 359-case dataset, structure-holdout split, seed,
response-scale U-Net, loss, batch size, and 120-epoch budget.  The dimension
model receives geometry as scalar dimensions; the SDF model receives the coil
union SDF and count-neutral mean source field.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.conference.scripts import (  # noqa: E402
    plot_gec_icp_representation_model_details as shared,
)


MODEL_CASE_ID = "icp_axisymmetric_dimension_sdf_bohm_optimization_model_case_v1"
MODEL_CASE_TITLE = "ICP Axisymmetric Dimension--SDF Bohm Optimization Model Case v1"
DEFAULT_OUT_DIR = (
    REPO_ROOT
    / "reports"
    / "icp_conference_materials"
    / MODEL_CASE_ID.removeprefix("icp_")
    / "representation_model_details"
)
DEFAULT_ERROR_LIMIT_PERCENT = 30.0
DEFAULT_CASE_ID = "case_g039_op04"

RUNS = (
    shared.RepresentationRun(
        key="dimension",
        display_name="Dimension vector",
        run_root=REPO_ROOT / "runs" / "icp_stage4_axisymmetric_dimension_v4",
        color="#0072B2",
        structure_input="llcoil, rrc, nncoil, rrce, zzc, pp, pp0; five static spatial channels",
    ),
    shared.RepresentationRun(
        key="sdf",
        display_name="SDF (union + mean source)",
        run_root=REPO_ROOT / "runs" / "icp_stage4_axisymmetric_neumann_v4",
        color="#D55E00",
        structure_input="pp, pp0; part_sdf_union + part_source_mean and five static spatial channels",
    ),
)


def _repo_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _write_index(
    path: Path,
    *,
    case_id: str,
    selection: dict[str, Any],
    metrics: dict[str, dict[str, float]],
) -> None:
    result_rows: list[str] = []
    for run in RUNS:
        leaderboard = shared._leaderboard_row(run)
        result_rows.append(
            "| {name} | {epoch} | {val:.6f} | {test_r2:.6f} | {case_rrmse:.4f} | {p99:.2f}% |".format(
                name=run.display_name,
                epoch=shared._selected_epoch(run),
                val=float(leaderboard["validation_selection_value"]),
                test_r2=float(leaderboard["test_r2_ne_plasma"]),
                case_rrmse=metrics[run.key]["relative_rmse"],
                p99=metrics[run.key]["signed_error_percent_abs_p99"],
            )
        )

    lines = [
        "# ICP Axisymmetric Dimension--SDF Bohm Optimization Model Case v1",
        "",
        "正式モデルケースの寸法入力モデルとSDF入力モデルについて、学習履歴と電子密度の空間再現性を同じ形式で示します。",
        "比較元の仕様は [モデルケース文書](../../../../docs/icp_axisymmetric_dimension_sdf_bohm_model_case.md) です。",
        "",
        "両runは359ケース、structure-holdout split、seed 411、response-scale U-Net、Loss、batch size 16、",
        "120 epochを共通化しています。SDF側の構造入力はunion SDF単独ではなく、`part_sdf_union + part_source_mean` です。",
        "",
        "## 本番用の主要図",
        "",
        "| 順序 | 内容 | PNG | PDF | SVG |",
        "|---:|---|---|---|---|",
        "| 1 | 寸法 / SDFの学習・validation loss | [PNG](dimension_sdf_learning_curves.png) | [PDF](dimension_sdf_learning_curves.pdf) | [SVG](dimension_sdf_learning_curves.svg) |",
        "| 2 | 共通holdoutケースの電子密度Truth / Prediction / Signed error | [PNG](dimension_vs_sdf_ne_comparison.png) | [PDF](dimension_vs_sdf_ne_comparison.pdf) | [SVG](dimension_vs_sdf_ne_comparison.svg) |",
        "",
        "### 学習履歴",
        "",
        "[![寸法 / SDF 学習履歴](dimension_sdf_learning_curves.png)](dimension_sdf_learning_curves.png)",
        "",
        "- 寸法: [PNG](dimension_learning_curve.png) / [PDF](dimension_learning_curve.pdf) / [SVG](dimension_learning_curve.svg)",
        "- SDF: [PNG](sdf_learning_curve.png) / [PDF](sdf_learning_curve.pdf) / [SVG](sdf_learning_curve.svg)",
        "",
        "### 電子密度の真値・予測値・誤差",
        "",
        f"共通test 36件から、両表現で電子密度誤差が中央値付近となる6-coilケース `{case_id}` を表示します。",
        f"選択規則: `{selection['method']}`。表現ごとの誤差rankは `{selection['per_representation_rank_zero_based']}` です。",
        "",
        "[![寸法 / SDF 電子密度比較](dimension_vs_sdf_ne_comparison.png)](dimension_vs_sdf_ne_comparison.png)",
        "",
        "- 寸法: [PNG](dimension_ne_truth_prediction_error.png) / [PDF](dimension_ne_truth_prediction_error.pdf) / [SVG](dimension_ne_truth_prediction_error.svg)",
        "- SDF: [PNG](sdf_ne_truth_prediction_error.png) / [PDF](sdf_ne_truth_prediction_error.pdf) / [SVG](sdf_ne_truth_prediction_error.svg)",
        "",
        "TruthとPredictionは両表現で共通の2--98 percentile色域です。Signed errorはpointwise相対誤差ではなく、",
        r"plasma内truth peakで正規化した `100 * (prediction - truth) / max(abs(truth[plasma]))` で、色域は共通の±30%です。",
        "",
        "| 構造表現 | 選択epoch（0始まり） | validation loss | test plasma $n_e$ $R^2$ | 表示case rel.RMSE | $|error|$ p99 |",
        "|---|---:|---:|---:|---:|---:|",
        *result_rows,
        "",
        "## 解釈上の注意",
        "",
        "- この図は学習済みサロゲートの収束と共通未学習構造での空間再現性を示すものです。",
        "- このモデルケースでは、電子密度のtest精度は寸法モデルの方が高く、SDFが全物理量で優れるとは結論しません。",
        "- SDF最適化候補は不等間隔・高さ傾斜・サイズ傾斜を含みますが、それらの独立変動は教師構造に含まれていません。",
        "- Bohm最適化値はサロゲート予測であり、最適候補の高忠実度ICP再解析は未完了です。",
        "",
        "## 対応するBohm最適化結果",
        "",
        "- [寸法モデル最適化](../../../../runs/icp_stage4_axisymmetric_dimension_r0_20_multiseed_v2/index.md)",
        "- [SDFモデル最適化](../../../../runs/icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1/index.md)",
        "- [寸法 / SDF比較](../../../../runs/icp_stage4_axisymmetric_dimension_vs_sdf_r0_20_v2/index.md)",
        "",
        "## 数値・再生成",
        "",
        "- [学習履歴CSV](learning_curves.csv)",
        "- [空間誤差CSV](spatial_metrics.csv)",
        "- [生成metadata](metadata.json)",
        "",
        "```powershell",
        ".venv-torch\\Scripts\\python.exe experiments\\conference\\scripts\\plot_icp_axisymmetric_dimension_sdf_bohm_model_case_v1.py",
        "```",
        "",
        "生成にはGit管理外の学習済みrun/checkpointが必要です。",
        "",
        "生成元: [plot_icp_axisymmetric_dimension_sdf_bohm_model_case_v1.py](../../../../experiments/conference/scripts/plot_icp_axisymmetric_dimension_sdf_bohm_model_case_v1.py)",
        "",
        "[モデルケース本番資料へ戻る](../index.md)",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--case-id",
        default=DEFAULT_CASE_ID,
        help=f"Common structure-holdout test case (default: {DEFAULT_CASE_ID}, joint-typical six-coil case).",
    )
    parser.add_argument("--error-limit-percent", type=float, default=DEFAULT_ERROR_LIMIT_PERCENT)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_payloads = [
        shared._read_json(run.run_root / "preprocessing" / "split" / f"split_{shared.PROTOCOL}_v1.json")
        for run in RUNS
    ]
    if split_payloads[0] != split_payloads[1]:
        raise ValueError("dimension and SDF runs do not use an identical structure-holdout split")

    histories = {run.key: shared._history(run) for run in RUNS}
    figure_outputs = shared._plot_learning_curves(
        RUNS,
        histories,
        out_dir,
        dpi=int(args.dpi),
        figure_title="ICP axisymmetric Bohm model case v1 | controlled U-Net learning curves",
    )
    shared._write_learning_curves(out_dir / "learning_curves.csv", RUNS, histories)

    pooled_median_case_id, _ = shared._select_common_case(RUNS)
    case_id = str(args.case_id).strip() or DEFAULT_CASE_ID
    audit = {run.key: shared._case_physical_rel_l2(run) for run in RUNS}
    missing = [run.key for run in RUNS if case_id not in audit[run.key]]
    if missing:
        raise ValueError(f"case {case_id!r} is not common to representations: {missing}")
    common_case_count = len(set.intersection(*(set(values) for values in audit.values())))
    per_representation_rank = {}
    for run in RUNS:
        ranked = sorted(audit[run.key].items(), key=lambda item: (item[1], item[0]))
        per_representation_rank[run.key] = next(
            index for index, (ranked_case_id, _) in enumerate(ranked) if ranked_case_id == case_id
        )
    selection = {
        "method": (
            "joint-typical conference case: both representation-specific electron-density relative-L2 "
            "ranks are near the test median; six active coils"
            if case_id == DEFAULT_CASE_ID
            else "explicit --case-id"
        ),
        "common_case_count": common_case_count,
        "pooled_upper_median_case_id_not_used": pooled_median_case_id,
        "mean_physical_rel_l2": float(np.mean([audit[run.key][case_id] for run in RUNS])),
        "per_representation_physical_rel_l2": {run.key: audit[run.key][case_id] for run in RUNS},
        "per_representation_rank_zero_based": per_representation_rank,
    }

    predictions: dict[str, shared.CasePrediction] = {}
    for run in RUNS:
        print(f"inferring {run.display_name}: {case_id}", flush=True)
        predictions[run.key] = shared._predict_case(run, case_id)
        shared._release_torch_cache()

    reference_truth = predictions[RUNS[0].key].truth
    for run in RUNS[1:]:
        if not np.allclose(reference_truth, predictions[run.key].truth, rtol=0.0, atol=0.0, equal_nan=True):
            raise ValueError(f"truth fields differ between controlled runs for {case_id}: {run.key}")

    field_limits = shared._shared_field_limits(predictions.values())
    error_limit_percent = float(args.error_limit_percent)
    if not np.isfinite(error_limit_percent) or error_limit_percent <= 0.0:
        raise ValueError("--error-limit-percent must be positive and finite")

    spatial_metrics: dict[str, dict[str, float]] = {}
    for run in RUNS:
        outputs, current_metrics = shared._plot_individual_spatial(
            run=run,
            data=predictions[run.key],
            field_limits=field_limits,
            error_limit_percent=error_limit_percent,
            out_dir=out_dir,
            dpi=int(args.dpi),
        )
        figure_outputs.extend(outputs)
        spatial_metrics[run.key] = current_metrics
        audit_value = float(selection["per_representation_physical_rel_l2"][run.key])
        if not np.isclose(current_metrics["relative_rmse"], audit_value, rtol=2.0e-5, atol=1.0e-7):
            raise ValueError(
                f"re-inferred relative RMSE does not match evaluation audit for {run.key}: "
                f"inference={current_metrics['relative_rmse']}, audit={audit_value}"
            )

    figure_outputs.extend(
        shared._plot_comparison(
            runs=RUNS,
            predictions=predictions,
            field_limits=field_limits,
            error_limit_percent=error_limit_percent,
            metrics=spatial_metrics,
            out_dir=out_dir,
            dpi=int(args.dpi),
            figure_title_prefix="ICP axisymmetric Bohm model case v1 | electron density",
        )
    )
    shared._write_spatial_metrics(
        out_dir / "spatial_metrics.csv",
        runs=RUNS,
        case_id=case_id,
        selection=selection,
        metrics=spatial_metrics,
    )
    _write_index(
        out_dir / "index.md",
        case_id=case_id,
        selection=selection,
        metrics=spatial_metrics,
    )

    split_payload = split_payloads[0]
    metadata = {
        "model_case_id": MODEL_CASE_ID,
        "title": MODEL_CASE_TITLE,
        "purpose": "Conference learning-history and electron-density spatial figures for the formal axisymmetric Dimension--SDF Bohm model case v1",
        "generator_script": _repo_path(Path(__file__)),
        "canonical_specification": "docs/icp_axisymmetric_dimension_sdf_bohm_model_case.md",
        "model_id": shared.MODEL_ID,
        "protocol": shared.PROTOCOL,
        "controlled_comparison": "same 359-case dataset, structure-holdout split, seed, response-scale U-Net, loss, batch size, and 120-epoch budget",
        "dataset_case_count": sum(len(split_payload.get(name, [])) for name in ("train", "val", "test")),
        "split_counts": {name: len(split_payload.get(name, [])) for name in ("train", "val", "test")},
        "case_id": case_id,
        "case_selection": selection,
        "case_conditions": predictions[RUNS[0].key].conditions,
        "density_field": {"id": shared.TARGET, "units": "m^-3"},
        "field_color_scale": {
            "shared_between_truth_prediction_and_representations": True,
            "percentiles": [2.0, 98.0],
            "limits": list(field_limits),
            "colormap": "jet",
        },
        "signed_error": {
            "definition": "100 * (prediction - truth) / max(abs(truth[plasma]))",
            "limits_percent": [-error_limit_percent, error_limit_percent],
            "colormap": "coolwarm",
        },
        "representations": [
            {
                "key": run.key,
                "display_name": run.display_name,
                "structure_input": run.structure_input,
                "run_root": _repo_path(run.run_root),
                "history_csv": _repo_path(run.metrics_path),
                "checkpoint": _repo_path(run.checkpoint_dir),
                "selected_epoch": shared._selected_epoch(run),
                "spatial_feature_source": predictions[run.key].spatial_feature_source,
                "metrics": spatial_metrics[run.key],
            }
            for run in RUNS
        ],
        "bohm_optimization_runs": {
            "dimension": "runs/icp_stage4_axisymmetric_dimension_r0_20_multiseed_v2",
            "sdf": "runs/icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1",
            "comparison": "runs/icp_stage4_axisymmetric_dimension_vs_sdf_r0_20_v2",
        },
        "high_fidelity_icp_validation": "not completed",
        "outputs": [_repo_path(path) for path in figure_outputs],
        "derived_data": [
            _repo_path(out_dir / "learning_curves.csv"),
            _repo_path(out_dir / "spatial_metrics.csv"),
        ],
        "source_artifact_note": "The runs and checkpoints under runs/ are generated local artifacts and are not tracked by Git.",
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
