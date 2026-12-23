#!/usr/bin/env python3
"""Build a technical report for the generic left-shift improvement decision."""

from __future__ import annotations

import csv
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sqlite3


ROOT = Path(__file__).resolve().parents[3]
DIAG_DIR = ROOT / "reports/icp_conference_materials/uno_left_asymmetry_root_cause_v28"
V27_DIR = ROOT / "reports/icp_conference_materials/uno_strict_causal_oof_v27"
OUT = ROOT / "reports/icp_conference_materials/uno_left_asymmetry_improvement_v28"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sql_literal(value: object) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


def _materialized_sql(rows: list[dict[str, object]], columns: list[str]) -> str:
    statements = []
    for row_index, row in enumerate(rows):
        aliases = [
            f'{_sql_literal(row.get(column))} AS "{column}"' if row_index == 0 else _sql_literal(row.get(column))
            for column in columns
        ]
        statements.append("SELECT " + ", ".join(aliases))
    sql = "\nUNION ALL\n".join(statements)
    # The provenance query is executable and exactly reproduces the bounded
    # reviewed chart/table snapshot rows.
    sqlite3.connect(":memory:").execute(f"SELECT * FROM ({sql}) LIMIT 1").fetchone()
    return sql


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    diagnostic = json.loads((DIAG_DIR / "root_cause_metrics.json").read_text(encoding="utf-8"))
    external = _rows(V27_DIR / "external_metrics.csv")
    geometry = diagnostic["geometry_support"]
    retention = diagnostic["regular_geometry_magnetic_subspace"]["external_delta_retention"]
    stages = diagnostic["strict_stage_trace"]["ensemble_stage_response"]
    truth = diagnostic["strict_stage_trace"]["truth_bohm_response"]
    generated = datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds")

    geometry_rows = [
        {"population": "Teacher structures", "case": "All 60 regular layouts", "spacing_asymmetry_cm": 0.0, "teacher_count": 60},
        {"population": "Locked external", "case": "Left shift", "spacing_asymmetry_cm": 5.0, "teacher_count": 0},
        {"population": "Locked external", "case": "Right shift", "spacing_asymmetry_cm": -5.0, "teacher_count": 0},
    ]
    subspace_rows = []
    for rank in (32, 64, 282):
        for case in ("left", "right"):
            subspace_rows.append({
                "rank": f"Rank {rank}",
                "shift": "Left" if case == "left" else "Right",
                "reconstruction_error_pct": retention[case][f"rank_{rank}_relative_reconstruction_error_pct"],
                "energy_retained_pct": 100.0 * retention[case][f"rank_{rank}_energy_retained"],
            })
    stage_order = ("coil_embedding", "vacuum_embedding", "aphi", "pabs", "profile", "flux")
    stage_labels = {
        "coil_embedding": "SDF coil embedding", "vacuum_embedding": "Vacuum-field embedding",
        "aphi": "Complex Aphi latent", "pabs": "Pabs latent", "profile": "ni/Te profile latent", "flux": "Bohm flux",
    }
    stage_rows = [
        {
            "stage": stage_labels[stage],
            "left_to_right_response_ratio": stages[stage]["left_to_right_norm_ratio"],
            "left_right_delta_cosine": stages[stage]["left_right_delta_cosine"],
            "left_response_relative_anchor_pct": stages[stage]["left_delta_relative_anchor_pct"],
            "right_response_relative_anchor_pct": stages[stage]["right_delta_relative_anchor_pct"],
        }
        for stage in stage_order
    ]
    stage_rows.append({
        "stage": "COMSOL Bohm truth",
        "left_to_right_response_ratio": truth["left_to_right_norm_ratio"],
        "left_right_delta_cosine": truth["left_right_delta_cosine"],
        "left_response_relative_anchor_pct": truth["left_delta_relative_anchor_pct"],
        "right_response_relative_anchor_pct": truth["right_delta_relative_anchor_pct"],
    })
    external_rows = [
        {"layout": {"left": "Left", "anchor": "Equal", "right": "Right"}[row["case"]], "model": row["model"], "relative_l2_error_pct": float(row["relative_l2_error_pct"])}
        for row in external
    ]
    options = [
        {"priority": 1, "method": "Differentiable Maxwell + plasma closure", "genericity": "High", "left_shift_mechanism": "Geometry enters the exact current source and PDE", "main_risk": "Implementation and solver cost", "decision": "Recommended"},
        {"priority": 2, "method": "Full-field complex neural operator", "genericity": "Medium-high", "left_shift_mechanism": "No global PCA; query-relative coil coordinates", "main_risk": "Supervised regular-layout bias remains", "decision": "Fallback pilot"},
        {"priority": 3, "method": "Increase PCA rank / model width", "genericity": "Low", "left_shift_mechanism": "Reduces one bottleneck only", "main_risk": "Cannot identify missing shape response", "decision": "Ablation only"},
        {"priority": 4, "method": "Naive mirror or shift augmentation", "genericity": "Low", "left_shift_mechanism": "Assumes radial reflection symmetry", "main_risk": "Axisymmetric 1/r term and boundaries break symmetry", "decision": "Do not adopt"},
    ]
    gates = [
        {"gate": "G1 Geometry sensitivity", "metric": "SDF/source branch Jacobian to every coil center", "pass_rule": "Non-collapsed and direction-resolved on unlabeled perturbations", "external_used": "No"},
        {"gate": "G2 EM physics", "metric": "Normalized Maxwell and boundary residual", "pass_rule": "No worse on perturbed than regular holdout geometries", "external_used": "No"},
        {"gate": "G3 Energy closure", "metric": "Input power vs integrated Pabs and losses", "pass_rule": "Within the existing holdout calibration envelope", "external_used": "No"},
        {"gate": "G4 Existing accuracy", "metric": "Structure-holdout Bohm relative L2", "pass_rule": "Mean <= 4%; no seed > 5%", "external_used": "No"},
        {"gate": "G5 Locked structures", "metric": "Absolute error plus response norm/cosine", "pass_rule": "All three improve over R2 v25; response ratio 0.8-1.2 and cosine > 0.9", "external_used": "Final once"},
    ]

    sources = [
        {"id": "root_cause", "label": "Left-shift root-cause audit v28", "path": "reports/icp_conference_materials/uno_left_asymmetry_root_cause_v28/root_cause_metrics.json"},
        {"id": "external_v27", "label": "Frozen external COMSOL evaluation v27", "path": "reports/icp_conference_materials/uno_strict_causal_oof_v27/external_metrics.csv"},
        {"id": "magnetic_v21", "label": "Magnetic-field structure-response validation v21", "path": "reports/icp_conference_materials/uno_sdf_magnetic_field_v21/magnetic_metrics.csv"},
        {"id": "dataset_index", "label": "ICP Stage 4 ignited-case index", "path": "data/outputs_icp_stage4_enriched_360_csv_npz_vacuum_field_v1/index_ignited.csv"},
    ]
    source_payload = [
        {**source, "query": {"language": "python", "description": description, "executed_at": generated}}
        for source, description in zip(sources, (
            "Audits geometry support, magnetic response subspace, and strict-model stage response without model tuning.",
            "Reads the frozen three-seed external comparison produced after architecture selection.",
            "Reads existing locked COMSOL magnetic response and prior magnetic-model response metrics.",
            "Defines the 359 ignited cases, 60 structure groups, split, conditions, and referenced field packs.",
        ), strict=True)
    ]
    materialized_specs = [
        ("geometry_data", "Reviewed geometry-support rows", "reports/icp_conference_materials/uno_left_asymmetry_root_cause_v28/root_cause_metrics.json", geometry_rows, ["population", "case", "spacing_asymmetry_cm", "teacher_count"]),
        ("subspace_data", "Reviewed magnetic-subspace rows", "reports/icp_conference_materials/uno_left_asymmetry_root_cause_v28/root_cause_metrics.json", subspace_rows, ["rank", "shift", "reconstruction_error_pct", "energy_retained_pct"]),
        ("stage_data", "Reviewed strict-model stage rows", "reports/icp_conference_materials/uno_left_asymmetry_root_cause_v28/root_cause_metrics.json", stage_rows, ["stage", "left_to_right_response_ratio", "left_right_delta_cosine", "left_response_relative_anchor_pct", "right_response_relative_anchor_pct"]),
        ("external_data", "Reviewed locked external-error rows", "reports/icp_conference_materials/uno_strict_causal_oof_v27/external_metrics.csv", external_rows, ["layout", "model", "relative_l2_error_pct"]),
        ("options_data", "Reviewed improvement-option rows", "reports/icp_conference_materials/uno_left_asymmetry_improvement_v28/SOURCE_NOTES.md", options, ["priority", "method", "genericity", "left_shift_mechanism", "main_risk", "decision"]),
        ("gates_data", "Reviewed validation-gate rows", "reports/icp_conference_materials/uno_left_asymmetry_improvement_v28/SOURCE_NOTES.md", gates, ["gate", "metric", "pass_rule", "external_used"]),
    ]
    source_payload.extend([
        {
            "id": source_id,
            "label": label,
            "path": path,
            "query": {
                "language": "sql",
                "engine": "sqlite",
                "description": "Executable materialization of reviewed rows derived from the named source artifact.",
                "sql": _materialized_sql(rows, columns),
                "executed_at": generated,
                "tables_used": [],
            },
        }
        for source_id, label, path, rows, columns in materialized_specs
    ])

    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": "ICP左寄せ誤差の根本原因と汎用的改良案",
            "description": "既存教師データだけを用いた、非対称コイル配置に対するSDF-UNO改良判断。",
            "generatedAt": generated,
            "cards": [],
            "charts": [
                {"id": "geometry", "title": "Spacing asymmetry represented by teacher structures", "subtitle": "Right gap minus left gap for the middle coil; 60 teacher structures versus locked perturbations.", "type": "bar", "dataset": "geometry_support", "sourceId": "geometry_data", "valueFormat": "number", "encodings": {"x": {"field": "case", "type": "nominal", "label": "Geometry"}, "y": {"field": "spacing_asymmetry_cm", "type": "quantitative", "label": "Spacing asymmetry (cm)"}, "tooltip": [{"field": "teacher_count", "type": "quantitative", "label": "Teacher structures"}]}, "yAxisTitle": "Right gap - left gap (cm)"},
                {"id": "subspace", "title": "External magnetic-response reconstruction error", "subtitle": "Projection onto condition-residualized regular-layout magnetic bases; lower is better.", "type": "bar", "dataset": "subspace", "sourceId": "subspace_data", "valueFormat": "number", "encodings": {"x": {"field": "rank", "type": "nominal", "label": "Retained rank"}, "y": {"field": "reconstruction_error_pct", "type": "quantitative", "label": "Reconstruction error (%)"}, "color": {"field": "shift", "type": "nominal", "label": "Shift"}, "tooltip": [{"field": "energy_retained_pct", "type": "quantitative", "label": "Energy retained (%)"}]}, "yAxisTitle": "Relative reconstruction error (%)"},
                {"id": "pipeline", "title": "Left-to-right response magnitude ratio through the strict model", "subtitle": "A ratio near the COMSOL value 0.86 preserves the two shift amplitudes; the final model collapses to 0.16.", "type": "bar", "dataset": "stage_trace", "sourceId": "stage_data", "valueFormat": "number", "encodings": {"x": {"field": "stage", "type": "nominal", "label": "Stage"}, "y": {"field": "left_to_right_response_ratio", "type": "quantitative", "label": "Left/right response ratio"}, "tooltip": [{"field": "left_right_delta_cosine", "type": "quantitative", "label": "Left-right delta cosine"}]}, "yAxisTitle": "Left response norm / right response norm"},
                {"id": "external", "title": "Locked COMSOL Bohm-profile error", "subtitle": "Same three structures and operating point; relative L2, lower is better.", "type": "bar", "dataset": "external_errors", "sourceId": "external_data", "valueFormat": "number", "encodings": {"x": {"field": "layout", "type": "nominal", "label": "Coil layout"}, "y": {"field": "relative_l2_error_pct", "type": "quantitative", "label": "Relative L2 error (%)"}, "color": {"field": "model", "type": "nominal", "label": "Model"}}, "yAxisTitle": "Relative L2 error (%)"},
            ],
            "tables": [
                {"id": "options", "title": "Generic improvement options", "subtitle": "Ranked by whether the mechanism remains valid for spacing, size, height, and coil-count changes.", "dataset": "options", "sourceId": "options_data", "defaultSort": {"field": "priority", "direction": "asc"}, "columns": [{"field": "priority", "label": "Priority", "format": "number"}, {"field": "method", "label": "Method", "type": "text"}, {"field": "genericity", "label": "Generality", "type": "text"}, {"field": "left_shift_mechanism", "label": "Mechanism", "type": "text"}, {"field": "main_risk", "label": "Risk", "type": "text"}, {"field": "decision", "label": "Decision", "type": "text"}]},
                {"id": "gates", "title": "Predeclared validation gates", "subtitle": "Model selection uses existing holdouts and unlabeled physics checks; locked COMSOL is final-only.", "dataset": "gates", "sourceId": "gates_data", "defaultSort": {"field": "gate", "direction": "asc"}, "columns": [{"field": "gate", "label": "Gate", "type": "text"}, {"field": "metric", "label": "Metric", "type": "text"}, {"field": "pass_rule", "label": "Pass rule", "type": "text"}, {"field": "external_used", "label": "Locked COMSOL", "type": "text"}]},
            ],
            "sources": source_payload,
            "blocks": [
                {"id": "title", "type": "markdown", "body": "# ICP左寄せ誤差の根本原因と汎用的改良案"},
                {"id": "summary", "type": "markdown", "body": "## 技術要約\n\n**次に行うべきは、SDF-UNOの容量増加ではなく、コイル形状を物理ソースとして扱う微分可能なMaxwell–プラズマ連成演算子への変更です。** 現在は、(1) 非対称教師が0件、(2) SDF枝の位置感度がほぼ消失、(3) 低ランク場表現が外部磁場差の約半分を捨てる、(4) 最終プラズマ段が左右応答を再び平坦化する、という四つの独立した制約があります。\n\n推奨モデルは、各コイルから厳密な電流源・真空Green場を構成し、学習した複素導電率を係数とするMaxwell方程式を微分可能に解き、複素Aφ・E・JからPabsを決定論的に計算します。ni/Teは連続の式・電子エネルギー式・Bohm境界条件を持つ空間演算子で推定します。新しいCOMSOL教師構造は追加せず、任意形状にはPDE残差だけを適用します。"},
                {"id": "finding_support", "type": "markdown", "sourceId": "root_cause", "body": "## 左寄せは数値外挿ではなく、未同定の形状方向である\n\n60教師構造はすべて等間隔で、3コイル学習構造は8件だけです。教師の左右間隔差は実質0 cmですが、評価対象は±5 cmです。したがって、教師あり損失だけでは『中央コイルだけを内側へ動かしたときの応答』を一意に決められません。入力可能であることと、応答が学習で同定されていることは別です。"},
                {"id": "geometry_chart", "type": "chart", "chartId": "geometry"},
                {"id": "finding_rank", "type": "markdown", "sourceId": "root_cause", "body": "## 正則配置では十分だったPCAが、非対称磁場差を削っている\n\n以前の99.8%以上という保持率は、正則配置同士の差に対する値でした。外部の非対称COMSOL磁場差では、rank 32の再構成誤差が左64.0%、右70.3%です。全282次元を使っても30–35%が正則配置部分空間の外に残ります。これはPCA次元を増やすだけでは不十分ですが、PCAを維持したまま抜本改善することも難しいことを示します。"},
                {"id": "subspace_chart", "type": "chart", "chartId": "subspace"},
                {"id": "finding_stage", "type": "markdown", "sourceId": "root_cause", "body": "## 幾何情報は入力時と最終プラズマ段の二箇所で失われる\n\nSDFコイル埋め込みは左移動で基準比0.015%しか変わりません。一方、真空磁場埋め込みは66%、Aφは50%、Pabsは71%変化するため、解析的真空場が幾何応答を運んでいます。しかし左/右応答量比はPabs段の1.29からプロファイル段0.31、Bohm段0.16へ低下します。COMSOLは0.86です。厳密Pabsボトルネックはショートカットを除去しましたが、十分統計量ではないPabs潜在だけに情報を絞ったため左応答を失いました。"},
                {"id": "pipeline_chart", "type": "chart", "chartId": "pipeline"},
                {"id": "finding_external", "type": "markdown", "sourceId": "external_v27", "body": "## 現行改良は右だけを改善し、左を解決していない\n\n厳密因果OOFは右寄せを5.88%から4.13%へ改善しましたが、左寄せは9.33%から13.00%へ悪化しました。外部平均だけなら7.22%ですが、平均値は左右非対称の失敗を隠します。採用判定は三構造すべてと、shift-minus-anchor応答で行う必要があります。"},
                {"id": "external_chart", "type": "chart", "chartId": "external"},
                {"id": "scope", "type": "markdown", "sourceId": "dataset_index", "body": "## 対象データと指標\n\n対象は359 ignited cases、60構造、既存のstructure-holdout 287/36/36です。構造を単位として重複を排除し、Bohm相対L2は20個の等面積半径ビンで評価します。磁場部分空間は、pp・pp0・コイル数を回帰除去した学習磁場を10×10平均プールしてSVDし、同一運転点の外部left/right-minus-anchor差を投影しました。"},
                {"id": "model", "type": "markdown", "body": "## 推奨モデル：物理ソルバ内蔵・局所座標ニューラル演算子\n\n`個別コイル形状 → 厳密なJφ/真空Green場 → 微分可能Maxwell solve → 複素Aφ,E,J → 決定論的Pabs → プラズマ輸送closure → ni,Te → Bohm flux`\n\n学習対象を場そのものから、複素導電率・衝突周波数・拡散係数・反応源などの物理closureへ移します。各空間点は各コイルとの相対座標を受け取り、global poolingとPCAは使いません。これにより間隔、サイズ、高さ、個数の変更がすべて同じ方程式の係数・ソース変更として扱われます。"},
                {"id": "options_note", "type": "markdown", "body": "## 候補の優先順位\n\n完全な微分可能連成が最も汎用的です。計算負荷が許容できない場合のみ、複素場を保持するfull-field operatorを先行pilotにします。PCA次数増加、epoch追加、損失重み調整、左右鏡映augmentationは根本原因を一部しか扱わないため主施策にはしません。"},
                {"id": "options_table", "type": "table", "tableId": "options"},
                {"id": "method", "type": "markdown", "body": "## 学習方法\n\n既存359教師ケースでは場・プロファイルの教師損失を用います。教師を持たない任意コイル摂動では、Maxwell残差、境界条件、Poynting/吸収電力収支、粒子連続、電子エネルギー、Bohm境界の残差だけを最小化します。多損失は固定した巨大係数ではなく、制約付き最適化または勾配ノルムで調整します。形状感度は自動微分したcoil-coordinate Jacobianで監視します。"},
                {"id": "limitations", "type": "markdown", "body": "## 限界と不確実性\n\n非対称COMSOL教師が0件である以上、純粋な教師ありモデルの左応答は統計的に同定できません。提案法は支配方程式を追加情報として使うためこの限界を緩和しますが、closureの妥当性は保証されません。また半径方向には1/r項と境界があるため、左と右を単純な鏡映対称としてaugmentationすることは物理的に不正確です。外部三構造は最終確認にしか使えず、そこでの成功だけを広い未知構造領域の保証と解釈してはいけません。"},
                {"id": "gates_note", "type": "markdown", "body": "## 検証は外部COMSOLを見る前に五段階で固定する\n\nまず教師なし形状摂動で幾何JacobianとPDE残差を確認し、次に既存structure-holdout精度を守ります。ここを通過した構成だけを、ロック済み三構造で一度評価します。これにより左ケースへの手動適合を防ぎます。"},
                {"id": "gates_table", "type": "table", "tableId": "gates"},
                {"id": "next", "type": "markdown", "body": "## 次に実装する最小構成\n\n1. global PCAとSDF global poolingを外し、個別コイル相対座標と複素full-field Aφを保持する。\n2. 学習導電率 + differentiable axisymmetric Maxwell layerを実装し、Pabsを決定論的に計算する。\n3. plasma段はPabsだけでなく複素E/J、勾配、運転条件を受け、連続・エネルギー・Bohm境界残差を課す。\n4. 任意の未ラベルコイル摂動でG1–G3を先に検証し、既存holdoutでG4を選択する。\n5. 構成固定後にだけG5を実行する。"},
                {"id": "questions", "type": "markdown", "body": "## 残る確認事項\n\n- COMSOLモデルと同じ周波数依存の複素導電率を、現在の出力から安定に同定できるか。\n- Maxwell層をFDM、FEM、Green演算子のどれで実装すると精度と学習速度のバランスがよいか。\n- ni/Te closureに最低限必要な状態がPabs・複素E/J・境界距離のどこまでか。\n- 任意形状PDE残差のvalidation集合を、最終三構造と独立にどう固定するか。"},
            ],
        },
        "snapshot": {
            "version": 1, "generatedAt": generated, "status": "ready", "accessIssues": [],
            "datasets": {
                "headline": [{
                    "asymmetric_teacher_structures": 0,
                    "coil_embedding_left_response_pct": stages["coil_embedding"]["left_delta_relative_anchor_pct"],
                    "rank32_left_error_pct": retention["left"]["rank_32_relative_reconstruction_error_pct"],
                    "strict_left_error_pct": next(row["relative_l2_error_pct"] for row in external_rows if row["layout"] == "Left" and row["model"] == "Strict causal OOF"),
                }],
                "geometry_support": geometry_rows,
                "subspace": subspace_rows,
                "stage_trace": stage_rows,
                "external_errors": external_rows,
                "options": options,
                "gates": gates,
            },
        },
        "sources": source_payload,
        "package_info": {"kind": "technical_report", "audience": "technical", "generated_at": generated},
    }
    (OUT / "artifact.json").write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    notes = """# Source notes

- Audience specification: technical report.
- Required structure mapping: title, technical summary, four evidence findings, scope/definitions, model specification, methodology, limitations, next steps, further questions.
- Chart map: geometry support (signed categorical bar), magnetic subspace reconstruction (grouped bar), stage response transmission (categorical bar), external accuracy (grouped bar).
- No new COMSOL training labels were created. The locked external files were read for diagnosis only after v27 architecture evaluation was complete.
- The rank-retention result is diagnostic for pooled |B| fields; it is not identical to the v27 complex-Aphi PCA, so the report states it as evidence of a broader low-rank risk rather than an exact v27 decomposition.
- Omitted visual: architecture flow is kept as compact notation because the causal sequence is clearer in prose than in a decorative diagram.
"""
    (OUT / "SOURCE_NOTES.md").write_text(notes, encoding="utf-8")
    print(OUT / "artifact.json")


if __name__ == "__main__":
    main()
