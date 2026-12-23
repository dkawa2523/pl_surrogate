#!/usr/bin/env python3
"""Build the canonical portable-report artifact for the formal v43 plan."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "reports/icp_conference_materials/icp_sdf_dimension_training_optimization_plan_v43"
EVIDENCE = REPORT / "evidence"
REEVAL = ROOT / "runs/icp_stage4_reeval_v43/legacy_common_height_v1"


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _source(source_id: str, label: str, path: str) -> dict[str, Any]:
    suffix = Path(path).suffix.lower()
    reader = "read_csv_auto" if suffix == ".csv" else "read_json_auto"
    sql = f"SELECT * FROM {reader}('{path}'" + (", header=true)" if suffix == ".csv" else ")")
    return {
        "id": source_id,
        "label": label,
        "path": path,
        "query": {
            "engine": "DuckDB",
            "language": "sql",
            "description": f"Reproducible extraction from {path}.",
            "sql": sql,
            "tables_used": [path],
        },
    }


def main() -> None:
    generated = datetime.now(timezone.utc).isoformat()
    source_dir = REPORT / "sources"
    source_dir.mkdir(parents=True, exist_ok=True)
    source_copies = {
        REEVAL / "common_external_metrics.csv": source_dir / "legacy_common_external_metrics.csv",
        REEVAL / "reproducibility_checks.csv": source_dir / "legacy_reproducibility_checks.csv",
        ROOT / "runs/icp_stage4_reeval_v43/v43_compact_quality_recheck.json": source_dir / "v43_compact_quality_recheck.json",
    }
    for source, target in source_copies.items():
        shutil.copyfile(source, target)
    coverage_all = [row for row in _csv(EVIDENCE / "representation_coverage.csv") if row["cohort"] == "all"]
    coverage_rows = [
        {
            "representation": row["representation"],
            "representable_layouts": int(row["representable_layouts"]),
            "total_layouts": int(row["total_layouts"]),
            "coverage_fraction": float(row["coverage_fraction"]),
            "excluded_or_projected_layouts": int(row["total_layouts"]) - int(row["representable_layouts"]),
            "cohort": "v43 all layouts",
        }
        for row in coverage_all
    ]

    common = _csv(REEVAL / "common_external_metrics.csv")
    selected_labels = {
        "SDF v38 shared-coil low-rank": "v38",
        "SDF v39A exact-source": "v39A",
        "SDF v39B strict bottleneck": "v39B",
        "SDF v40-P geometry-path": "v40-P",
        "SDF v40-G local-frame": "v40-G",
        "SDF v41-K1": "v41-K1",
        "SDF v41-CVJ": "v41-CVJ",
    }
    past_rows = []
    for row in common:
        if row["model"] not in selected_labels:
            continue
        past_rows.append(
            {
                "version": selected_labels[row["model"]],
                "model": row["model"],
                "mean_response_gain": float(row["mean_response_gain"]),
                "mean_stress_l2_pct": float(row["mean_stress_l2_pct"]),
                "anchor_l2_pct": float(row["anchor_l2_pct"]),
                "mean_direction_cosine": float(row["mean_direction_cosine"]),
                "delta_mean_gain_vs_v38": float(row["delta_mean_gain_vs_v38"]),
            }
        )

    model_rows = _csv(EVIDENCE / "formal_model_suite.csv")
    gate_rows = _csv(EVIDENCE / "formal_evaluation_gates.csv")
    split_rows = [
        {
            "dataset": row["dataset"],
            "train": int(row["train"]),
            "validation": int(row["validation"]),
            "test": int(row["test"]),
            "total_ignited": int(row["total_ignited"]),
            "separate_off_state": int(row["separate_off_state"]),
        }
        for row in _csv(EVIDENCE / "dataset_split_summary.csv")
    ]
    repro = _csv(REEVAL / "reproducibility_checks.csv")
    exact_reproductions = sum(row["reproduced_exactly"].lower() == "true" for row in repro)

    sources = [
        _source("coverage", "v43 representation coverage audit", "evidence/representation_coverage.csv"),
        _source("legacy_metrics", "Frozen checkpoint common re-evaluation", "sources/legacy_common_external_metrics.csv"),
        _source("reproducibility", "Frozen checkpoint reproducibility checks", "sources/legacy_reproducibility_checks.csv"),
        _source("models", "Formal model suite", "evidence/formal_model_suite.csv"),
        _source("gates", "Formal evaluation gates", "evidence/formal_evaluation_gates.csv"),
        _source("splits", "Formal dataset splits", "evidence/dataset_split_summary.csv"),
        _source("quality", "v43 compact quality recheck", "sources/v43_compact_quality_recheck.json"),
    ]

    cards = [
        {
            "id": "combined_cases",
            "description": "Ignited回帰へ使用できるlegacy+v43の合計。",
            "dataset": "headline",
            "sourceId": "splits",
            "metrics": [{"label": "Combined ignited cases", "field": "combined_cases", "format": "number"}],
        },
        {
            "id": "dimension_coverage",
            "description": "現行Dimension manifoldが元形状のまま表せるv43 layout比率。",
            "dataset": "headline",
            "sourceId": "coverage",
            "metrics": [{"label": "Dimension exact coverage", "field": "dimension_coverage", "format": "percent"}],
        },
        {
            "id": "sdf_coverage",
            "description": "per-coil SDFが元形状のまま表せるv43 layout比率。",
            "dataset": "headline",
            "sourceId": "coverage",
            "metrics": [{"label": "SDF exact coverage", "field": "sdf_coverage", "format": "percent"}],
        },
        {
            "id": "reproduced_versions",
            "description": "旧配列と最大絶対差0で再現したversion report数。",
            "dataset": "headline",
            "sourceId": "reproducibility",
            "metrics": [{"label": "Exactly reproduced reports", "field": "reproduced_versions", "format": "number"}],
        },
    ]

    charts = [
        {
            "id": "coverage_chart",
            "title": "Exact geometry encoding coverage",
            "subtitle": "120 v43 layouts; projection to a different regular structure is counted as not exact.",
            "type": "bar",
            "dataset": "coverage",
            "sourceId": "coverage",
            "encodings": {
                "x": {"field": "representation", "type": "nominal", "label": "Geometry representation"},
                "y": {"field": "coverage_fraction", "type": "quantitative", "label": "Exact encoding coverage", "format": "percent"},
            },
            "yAxisTitle": "Exact encoding coverage",
            "valueFormat": "percent",
            "layout": "full",
        },
        {
            "id": "gain_chart",
            "title": "Mean structural response gain",
            "subtitle": "Mild/Strong height stress average; 1.0 matches COMSOL response amplitude.",
            "type": "bar",
            "dataset": "past_versions",
            "sourceId": "legacy_metrics",
            "encodings": {
                "x": {"field": "version", "type": "ordinal", "label": "Frozen version"},
                "y": {"field": "mean_response_gain", "type": "quantitative", "label": "Predicted / COMSOL response amplitude", "format": "number"},
            },
            "yAxisTitle": "Response gain (ideal = 1.0)",
            "valueFormat": "number",
            "layout": "full",
        },
        {
            "id": "l2_chart",
            "title": "Mean profile relative L2",
            "subtitle": "Mild/Strong height stress average; lower is better, but it does not by itself prove correct response amplitude.",
            "type": "bar",
            "dataset": "past_versions",
            "sourceId": "legacy_metrics",
            "encodings": {
                "x": {"field": "version", "type": "ordinal", "label": "Frozen version"},
                "y": {"field": "mean_stress_l2_pct", "type": "quantitative", "label": "Relative L2", "format": "number"},
            },
            "yAxisTitle": "Relative L2 (%)",
            "valueFormat": "number",
            "layout": "full",
        },
    ]

    tables = [
        {
            "id": "models_table",
            "title": "Formal model suite",
            "dataset": "models",
            "sourceId": "models",
            "defaultSort": {"field": "model", "direction": "asc"},
            "columns": [
                {"field": "model", "label": "Model", "type": "text"},
                {"field": "role", "label": "Role", "type": "text"},
                {"field": "geometry_input", "label": "Geometry input", "type": "text"},
                {"field": "training_scope", "label": "Training scope", "type": "text"},
            ],
        },
        {
            "id": "gates_table",
            "title": "Pre-registered G4 gates",
            "dataset": "gates",
            "sourceId": "gates",
            "defaultSort": {"field": "level", "direction": "asc"},
            "columns": [
                {"field": "level", "label": "Level", "type": "text"},
                {"field": "metric", "label": "Metric", "type": "text"},
                {"field": "definition", "label": "Plain definition", "type": "text"},
                {"field": "G4_gate", "label": "Gate", "type": "text"},
            ],
        },
        {
            "id": "splits_table",
            "title": "Frozen training, validation, and test cases",
            "dataset": "splits",
            "sourceId": "splits",
            "defaultSort": {"field": "total_ignited", "direction": "desc"},
            "columns": [
                {"field": "dataset", "label": "Dataset", "type": "text"},
                {"field": "train", "label": "Train", "format": "number"},
                {"field": "validation", "label": "Validation", "format": "number"},
                {"field": "test", "label": "Test", "format": "number"},
                {"field": "total_ignited", "label": "Ignited total", "format": "number"},
                {"field": "separate_off_state", "label": "Off-state separate", "format": "number"},
            ],
        },
    ]

    blocks = [
        {"id": "title", "type": "markdown", "body": "# ICP SDF・寸法モデル 正式学習／最適化評価計画"},
        {"id": "technical_summary", "type": "markdown", "body": "## 技術要約\n\n正式版は **D0（現行Dimension manifold）・D1（明示寸法set対照）・SDF-F（per-coil SDF+解析EM）** の3本に限定する。過去版の完全再推論ではv38が構造応答振幅の最大baseline、v40-Gが絶対profile L2の最良だったが、v39–v41の複雑化はいずれもv38の応答振幅を超えなかった。追加v43教師で旧データの個別構造mode不足を解消し、matched structural-response lossを中心に最初から学習し直す。"},
        {"id": "headline", "type": "metric-strip", "cardIds": ["combined_cases", "dimension_coverage", "sdf_coverage", "reproduced_versions"]},
        {"id": "coverage_intro", "type": "markdown", "sourceId": "coverage", "body": "## SDFの主張はまず『元構造を入力できる範囲』で成立する\n\n横軸は表現方法、縦軸はv43の120構造を別形状へ投影せず正確に記述できる割合である。Dimensionへ数値を入れて推論を実行できることと、その入力が対象構造を表していることは区別する。"},
        {"id": "coverage", "type": "chart", "chartId": "coverage_chart", "layout": "full"},
        {"id": "coverage_interpretation", "type": "markdown", "sourceId": "coverage", "body": "現行Dimension manifoldは22/120構造（18.3%）、per-coil SDFは120/120構造を正確に記述する。残り98構造にDimension出力を出しても、それは投影された規則構造の推論であり、元構造の検証済み予測ではない。"},
        {"id": "past_intro", "type": "markdown", "sourceId": "legacy_metrics", "body": "## 過去の複雑化は構造応答振幅のplateauを破らなかった\n\n応答gainは構造変更によるCOMSOL変化量に対し、モデルがどれだけ変化したかを表す。1.0が理想、0が無応答である。全版を同じ保存checkpoint・3 seed・同じ高さケースで再推論した。"},
        {"id": "gain", "type": "chart", "chartId": "gain_chart", "layout": "full"},
        {"id": "gain_interpretation", "type": "markdown", "sourceId": "legacy_metrics", "body": "v38の平均gain 0.429が後期版で最大だった。v39A/Bの厳密source化、v40-Pのpath、v41の一次・二次kernelはいずれも改善せず、旧教師にない個別高さmodeをarchitectureだけで作れないという診断と整合する。"},
        {"id": "l2_intro", "type": "markdown", "sourceId": "legacy_metrics", "body": "## 絶対profile誤差と構造応答は別の順位になる\n\n横軸はMild/Strongの平均relative L2で、低いほど良い。構造を変えたときの振幅が平坦でもanchor fitが良ければL2は下がり得るため、上のgainと必ず対で読む。"},
        {"id": "l2", "type": "chart", "chartId": "l2_chart", "layout": "full"},
        {"id": "l2_interpretation", "type": "markdown", "sourceId": "legacy_metrics", "body": "v40-Gは平均L2 2.357%で最良だがgainは0.418でv38未満だった。したがってcoil-local表現は入力部品として残すが、v40-G head自体は正式予測器に採用しない。"},
        {"id": "scope", "type": "markdown", "body": "## 957ケースを役割固定して学習する\n\nG1+G2とlegacy trainだけでfitし、G3+legacy validationでloss、checkpoint、coverage閾値を固定する。G4+legacy testは最後に一度だけ評価する。v43のoff-state 2件とlegacy off-state 1件はignited回帰へ混ぜない。v43の再品質走査は598/598 case、failure 0、split leakage 0で、design metadataとの差2件はこのoff-state除外に対応する既知の警告である。"},
        {"id": "splits", "type": "table", "tableId": "splits_table", "layout": "full"},
        {"id": "models_intro", "type": "markdown", "sourceId": "models", "body": "## 正式モデルは3本だけに絞る\n\nD0は現在の制約付き探索baseline、D1はSDF優位が単なる変数増加でないかを確かめる一度限りの科学的対照、SDF-Fは自由構造の正式候補である。D1とSDF-Fは同じケース、UNO trunk、出力、loss、ほぼ同じparameter budgetで比較する。"},
        {"id": "models", "type": "table", "tableId": "models_table", "layout": "full"},
        {"id": "method", "type": "markdown", "body": "## 学習は4役のlossに限定する\n\nabsolute plasma field、共通EM補助教師（Aphi/Pabs）、wafer Bohm profile、同一operation構造pairのmatched responseの4項だけを使う。train RMSで無次元化し、G3 ablationはresponse lossあり/なしの1比較に限定する。Br/Bz COMSOL教師はv43にしかないため957ケースの主lossへ混ぜず、解析的unit Aphi/Br/Bzを全ケース共通の構造carrierとして入力する。"},
        {"id": "gates_intro", "type": "markdown", "sourceId": "gates", "body": "## G4を開く前に成功条件を固定する\n\n主KPIは『構造変化誤差』『Bohm Dmax絶対誤差』『COMSOL offline regret』の3つである。field L2だけ、またはsurrogate最適値だけでSDF優位を判定しない。"},
        {"id": "gates", "type": "table", "tableId": "gates_table", "layout": "full"},
        {"id": "optimization", "type": "markdown", "body": "## 最適化は盲検poolから始め、gate通過後だけ連続探索する\n\nまずG4の20構造をCOMSOL真値付き封印poolとして、center operationのtop-1 regretと5運転点worstのrobust rankingを評価する。D0は正確に表せる5構造、D1/SDF-Fは20構造を評価し、共通5構造でaccuracy、全探索範囲で到達値を分ける。その後だけ既存Dmax・密度制約で連続探索し、最終結論はCOMSOL再解析値で出す。"},
        {"id": "limitations", "type": "markdown", "body": "## 結論の境界\n\n今回の再評価は過去版の処理効果を再現したが、高さ3ケースは未使用testではない。exact encoding coverage 100%は予測精度100%を意味しない。D1がSDF-Fと同等なら、主張は『SDF固有の精度優位』ではなく『現行Dimension manifoldより広い構造generatorを扱える』へ修正する。"},
        {"id": "next", "type": "markdown", "body": "## 実行順\n\n1. legacy coil vectorのcontract audit。\n2. 10 epoch integrity smoke。\n3. G3でresponse lossあり/なしの1 ablation。\n4. 3 seed full training。\n5. G4を一度だけunseal。\n6. offline regret評価。\n7. gate通過時のみ連続最適化とCOMSOL再解析。"},
        {"id": "questions", "type": "markdown", "body": "## 最終的に答える問い\n\nSDF-FはD1より未知構造の変化量を正確に捉えるか。SDF-Fが選んだ構造はCOMSOLでも低いDmaxを持つか。改善が特定coil countやfamilyだけに偏らないか。この3問をG4とCOMSOL regretで判定する。"},
    ]

    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": "ICP SDF・寸法モデル 正式学習／最適化評価計画",
            "description": "v43追加データを用いた正式モデル選定、過去版再評価、盲検最適化評価の技術計画。",
            "generatedAt": generated,
            "cards": cards,
            "charts": charts,
            "tables": tables,
            "sources": sources,
            "blocks": blocks,
        },
        "snapshot": {
            "version": 1,
            "generatedAt": generated,
            "status": "ready",
            "datasets": {
                "headline": [{"combined_cases": 957, "dimension_coverage": 22 / 120, "sdf_coverage": 1.0, "reproduced_versions": exact_reproductions}],
                "coverage": coverage_rows,
                "past_versions": past_rows,
                "models": model_rows,
                "gates": gate_rows,
                "splits": split_rows,
            },
        },
        "sources": sources,
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "artifact.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(REPORT / "artifact.json")


if __name__ == "__main__":
    main()
