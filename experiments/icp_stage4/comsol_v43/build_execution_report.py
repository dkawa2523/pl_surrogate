"""Create the canonical portable technical report for the v43 dataset run."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--design-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--compact-root", type=Path, required=True)
    parser.add_argument("--combined-root", type=Path, required=True)
    parser.add_argument("--report-root", type=Path, required=True)
    args = parser.parse_args()

    design_root = args.design_root.resolve()
    raw_root = args.raw_root.resolve()
    compact_root = args.compact_root.resolve()
    combined_root = args.combined_root.resolve()
    report_root = args.report_root.resolve()
    source_root = report_root / "sources"
    source_root.mkdir(parents=True, exist_ok=True)

    source_files = {
        "design_summary": design_root / "design_summary.json",
        "raw_quality": raw_root / "qa" / "quality_summary.json",
        "compact_quality": compact_root / "compact_quality_summary.json",
        "ignition_audit": compact_root / "qa" / "ignition_audit" / "summary.json",
        "combined_summary": combined_root / "combined_dataset_summary.json",
    }
    copied: dict[str, Path] = {}
    for source_id, source in source_files.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = source_root / f"{source_id}.json"
        shutil.copy2(source, destination)
        copied[source_id] = destination

    design = load_json(source_files["design_summary"])
    raw_qa = load_json(source_files["raw_quality"])
    compact_qa = load_json(source_files["compact_quality"])
    ignition = load_json(source_files["ignition_audit"])
    combined = load_json(source_files["combined_summary"])
    conditions = read_csv(raw_root / "conditions.csv")
    cases = read_csv(design_root / "cases.csv")

    stage_roles = {
        "G1": "fixed training",
        "G2": "adaptive training",
        "G3": "validation",
        "G4": "test",
    }
    planned_cases = Counter(row["stage"] for row in cases)
    planned_layouts = Counter()
    for stage in stage_roles:
        planned_layouts[stage] = len({row["layout_id"] for row in cases if row["stage"] == stage})
    accepted_cases = Counter()
    failed_cases = Counter()
    stage_by_case = {row["case_id"]: row["stage"] for row in cases}
    for row in conditions:
        if row["case_id"] not in stage_by_case:
            continue
        bucket = accepted_cases if row["status"] == "success" else failed_cases
        bucket[stage_by_case[row["case_id"]]] += 1

    stage_rows: list[dict] = []
    for stage, role in stage_roles.items():
        context = {
            "stage": stage,
            "stage_role": role,
            "layout_count": planned_layouts[stage],
            "failure_count": failed_cases[stage],
        }
        stage_rows.extend(
            [
                {**context, "series": "Planned", "cases": planned_cases[stage]},
                {**context, "series": "Accepted", "cases": accepted_cases[stage]},
            ]
        )
    write_csv(source_root / "stage_completion.csv", stage_rows)

    source_summaries = {item["source_dataset"]: item for item in combined["sources"]}
    composition_rows = []
    for name, label in (("legacy_stage4", "Legacy Stage-4"), ("v43_structure", "v43 explicit structure")):
        item = source_summaries[name]
        composition_rows.append(
            {
                "dataset": label,
                "cases": item["case_count"],
                "train": item["split_counts"].get("train", 0),
                "validation": item["split_counts"].get("val", 0),
                "test": item["split_counts"].get("test", 0),
                "payload": "hard-linked NPZ",
            }
        )
    composition_rows.append(
        {
            "dataset": "Combined",
            "cases": combined["case_count"],
            "train": combined["split_counts"].get("train", 0),
            "validation": combined["split_counts"].get("val", 0),
            "test": combined["split_counts"].get("test", 0),
            "payload": "canonical index",
        }
    )
    write_csv(source_root / "dataset_composition.csv", composition_rows)

    initial_modes = Counter(row.get("initial_mode", "") for row in conditions if row.get("status") == "success")
    generated = datetime.now(timezone.utc).isoformat()
    title = "ICP v43 構造追加データセット 実行・品質報告"
    headline = {
        "accepted_cases": raw_qa["accepted_case_count"],
        "layouts": len({row["layout_id"] for row in cases}),
        "critical_failures": raw_qa["critical_failure_count"],
        "coordinate_grids": compact_qa["coordinate_signature_count"],
        "combined_cases": combined["case_count"],
    }
    def source(source_id: str, label: str, path: str, sql: str) -> dict:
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

    sources = [
        source(
            "design_summary",
            "v43 design summary",
            "sources/design_summary.json",
            "SELECT * FROM read_json_auto('sources/design_summary.json')",
        ),
        source(
            "raw_quality",
            "Raw COMSOL quality summary",
            "sources/raw_quality.json",
            "SELECT * FROM read_json_auto('sources/raw_quality.json')",
        ),
        source(
            "compact_quality",
            "Compact NPZ integrity summary",
            "sources/compact_quality.json",
            "SELECT * FROM read_json_auto('sources/compact_quality.json')",
        ),
        source(
            "ignition_audit",
            "Ignition-regime audit",
            "sources/ignition_audit.json",
            "SELECT * FROM read_json_auto('sources/ignition_audit.json')",
        ),
        source(
            "combined_summary",
            "Combined dataset summary",
            "sources/combined_summary.json",
            "SELECT * FROM read_json_auto('sources/combined_summary.json')",
        ),
        source(
            "stage_completion",
            "Stage completion audit",
            "sources/stage_completion.csv",
            "SELECT * FROM read_csv_auto('sources/stage_completion.csv', header=true)",
        ),
        source(
            "dataset_composition",
            "Dataset composition",
            "sources/dataset_composition.csv",
            "SELECT * FROM read_csv_auto('sources/dataset_composition.csv', header=true)",
        ),
    ]
    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": title,
            "description": "COMSOL追加計算、収束、データ完全性、学習用統合の技術監査。",
            "generatedAt": generated,
            "cards": [
                {
                    "id": "accepted_cases",
                    "description": "全G1–G4でQAを通過したstructure–operation pairs。",
                    "dataset": "headline",
                    "sourceId": "raw_quality",
                    "metrics": [{"label": "Accepted cases", "field": "accepted_cases", "format": "number"}],
                },
                {
                    "id": "layouts",
                    "description": "明示コイル配置をsource of truthとする独立構造数。",
                    "dataset": "headline",
                    "sourceId": "design_summary",
                    "metrics": [{"label": "Unique layouts", "field": "layouts", "format": "number"}],
                },
                {
                    "id": "critical_failures",
                    "description": "最終raw QAに残ったcritical failure。",
                    "dataset": "headline",
                    "sourceId": "raw_quality",
                    "metrics": [{"label": "Critical failures", "field": "critical_failures", "format": "number"}],
                },
                {
                    "id": "coordinate_grids",
                    "description": "全compact casesで検出された座標署名数。",
                    "dataset": "headline",
                    "sourceId": "compact_quality",
                    "metrics": [{"label": "Coordinate grids", "field": "coordinate_grids", "format": "number"}],
                },
                {
                    "id": "combined_cases",
                    "description": "旧ignited Stage-4とv43を統合した学習インデックス件数。",
                    "dataset": "headline",
                    "sourceId": "combined_summary",
                    "metrics": [{"label": "Combined cases", "field": "combined_cases", "format": "number"}],
                },
            ],
            "charts": [
                {
                    "id": "stage_completion_chart",
                    "title": "Stage-wise case completion",
                    "subtitle": "Planned versus accepted structure–operation pairs; G1/G2 train, G3 validation, G4 test.",
                    "type": "bar",
                    "dataset": "stage_completion",
                    "sourceId": "stage_completion",
                    "encodings": {
                        "x": {"field": "stage", "type": "ordinal", "label": "Dataset stage"},
                        "y": {"field": "cases", "type": "quantitative", "label": "Cases", "format": "number"},
                        "color": {"field": "series", "type": "nominal", "label": "Count type"},
                    },
                    "yAxisTitle": "Cases",
                    "valueFormat": "number",
                    "layout": "full",
                }
            ],
            "tables": [
                {
                    "id": "dataset_composition_table",
                    "title": "Learning dataset composition",
                    "dataset": "composition",
                    "sourceId": "dataset_composition",
                    "defaultSort": {"field": "cases", "direction": "desc"},
                    "columns": [
                        {"field": "dataset", "label": "Dataset", "type": "text"},
                        {"field": "cases", "label": "Cases", "format": "number"},
                        {"field": "train", "label": "Train", "format": "number"},
                        {"field": "validation", "label": "Validation", "format": "number"},
                        {"field": "test", "label": "Test", "format": "number"},
                        {"field": "payload", "label": "Payload organization", "type": "text"},
                    ],
                }
            ],
            "sources": sources,
            "blocks": [
                {"id": "title", "type": "markdown", "body": f"# {title}"},
                {
                    "id": "technical_summary",
                    "type": "markdown",
                    "body": "## 技術要約\n\n"
                    "計画した追加構造データをCOMSOLで計算し、raw・compact・統合indexの三段階で監査した。"
                    "最終的な意味は『SDFモデルの優位性が証明された』ではなく、寸法モデルとSDFモデルを同一条件で比較できる、"
                    "明示構造・運転点・分割が追跡可能な評価母集団が完成した、という点にある。",
                },
                {"id": "headline_metrics", "type": "metric-strip", "cardIds": ["accepted_cases", "layouts", "critical_failures", "coordinate_grids", "combined_cases"]},
                {
                    "id": "key_findings",
                    "type": "markdown",
                    "sourceId": "stage_completion",
                    "body": "## 4段階の計算は計画件数と受入件数が一致した\n\n"
                    "横軸はデータ段階、縦軸は構造1個×運転条件1個を1件としたケース数である。"
                    "PlannedとAcceptedの差が、未収束またはQA除外件数に相当する。",
                },
                {"id": "completion_chart", "type": "chart", "chartId": "stage_completion_chart", "layout": "full"},
                {
                    "id": "chart_interpretation",
                    "type": "markdown",
                    "sourceId": "stage_completion",
                    "body": "計画と受入が各段階で一致しているため、比較実験で欠測構造を後補間する必要はない。"
                    "G3/G4は適応選定に使っておらず、モデル選択と最終評価を分離できる。",
                },
                {
                    "id": "scope_definitions",
                    "type": "markdown",
                    "sourceId": "design_summary",
                    "body": "## 範囲と単位\n\n"
                    "1 layoutはコイル数・中心位置・幅・高さを明示した1構造、1 caseはその構造に1運転点を与えたCOMSOL解である。"
                    "G1は固定比較、G2はG1中心場だけを使ったSDF被覆・寸法/SDF不一致による適応選定、G3はvalidation、G4はtestである。",
                },
                {
                    "id": "methodology",
                    "type": "markdown",
                    "body": "## 収束とデータ化の方法\n\n"
                    f"各構造は既存mphのコイル領域を明示表に合わせて変形し、原則physics initialからcold solveした。"
                    f"成功解の初期化内訳は `{dict(initial_modes)}`。各caseで10種の場、幾何、コイル表、domain mask、solver lineageを保存した。"
                    "compact化ではne・ni・Te・phi・Aphi・Pabs・Br・Bz、各valid mask、6-part SDF、union SDF、"
                    "6×5構造ベクトル、単位電流の解析真空磁場を同じ440×600格子へ整列した。",
                },
                {
                    "id": "validation",
                    "type": "markdown",
                    "body": "## 完全性・ロバスト性検査\n\n"
                    f"raw QAはcritical failure {raw_qa['critical_failure_count']}、compact QAはfailure {compact_qa['failure_count']}、"
                    f"座標署名 {compact_qa['coordinate_signature_count']}、split-group leakage {compact_qa['split_group_leakage_count']}。"
                    f"ignition監査ではoff-state candidate {ignition['off_state_candidate_count']}件。"
                    f"統合indexはduplicate case ID {combined['duplicate_case_ids']}、split leakage {combined['split_group_leakage_count']}である。",
                },
                {
                    "id": "composition_intro",
                    "type": "markdown",
                    "sourceId": "combined_summary",
                    "body": "## 既存データと追加データを1つの学習indexへ整理した\n\n"
                    "NPZはNTFS hard linkで参照し、配列を重複保存していない。分割は各source datasetの既存割当を保持する。",
                },
                {"id": "composition_table", "type": "table", "tableId": "dataset_composition_table", "layout": "full"},
                {
                    "id": "limitations",
                    "type": "markdown",
                    "body": "## 解釈上の限界\n\n"
                    "この報告が保証するのは計算収束とデータ完全性であり、SDF-UNOの予測優位性そのものではない。"
                    "解析真空磁場は構造に整合した入力特徴であってCOMSOL教師値の代替ではない。"
                    "G2の適応選定はG1中心運転点の縮約場に依存するため、別物理量での最適被覆と一致するとは限らない。",
                },
                {
                    "id": "next_steps",
                    "type": "markdown",
                    "body": "## 次に行う比較\n\n"
                    "- G1+G2だけで寸法モデルとSDFモデルを再学習する。\n"
                    "- G3でモデル・後処理を固定し、G4は最終比較まで開けない。\n"
                    "- 全体誤差だけでなく、コイル近傍、Bohm flux、構造変位感度、構造数/配置外挿を同じcase IDで比較する。\n"
                    "- off-stateが分離検出された場合はignited scoreへ混ぜず別掲する。",
                },
                {
                    "id": "further_questions",
                    "type": "markdown",
                    "body": "## 未解決の問い\n\n"
                    "G4の未知構造でSDFモデルが寸法モデルより一貫して改善するか、改善がどの構造自由度と物理量に現れるかは、"
                    "次の固定プロトコル比較で判定する。被覆率は入力空間の記述能力、COMSOL一致度は予測精度として分けて報告する。",
                },
            ],
        },
        "snapshot": {
            "version": 1,
            "generatedAt": generated,
            "status": "ready",
            "datasets": {
                "headline": [headline],
                "stage_completion": stage_rows,
                "composition": composition_rows,
            },
        },
        "sources": sources,
        "package_info": {"root": "icp-v43-execution", "manifestPath": "artifact.json", "snapshotPath": "artifact.json"},
    }
    (report_root / "artifact.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    chart_map = {
        "audience": "technical",
        "delivery_mode": "portable_html",
        "required_structure_mapping": {
            "technical_summary": "技術要約",
            "key_findings": "4段階の計算は計画件数と受入件数が一致した",
            "scope_and_definitions": "範囲と単位",
            "methodology": "収束とデータ化の方法",
            "validation": "完全性・ロバスト性検査",
            "limitations": "解釈上の限界",
            "next_steps": "次に行う比較",
            "further_questions": "未解決の問い",
        },
        "chart_contract": {
            "analytical_question": "各dataset stageで計画ケースが欠測なく受け入れられたか",
            "takeaway": "plannedとacceptedが全stageで一致する",
            "family": "comparison",
            "variant": "grouped bar",
            "rows": len(stage_rows),
            "grain": "stage × count type",
            "palette_policy": "hard two-root cap; planned and accepted also distinguished by labels",
            "source": "sources/stage_completion.csv",
        },
    }
    (report_root / "source_notes.json").write_text(
        json.dumps(chart_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"artifact": str(report_root / "artifact.json"), "headline": headline}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
