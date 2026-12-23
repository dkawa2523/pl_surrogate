#!/usr/bin/env python3
"""Build the technical MCP report for v29 improvement drivers and headroom."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DIAG = ROOT / "reports/icp_conference_materials/uno_local_field_drivers_v30"
V29 = ROOT / "reports/icp_conference_materials/uno_local_field_operator_v29"
V28 = ROOT / "reports/icp_conference_materials/uno_left_asymmetry_root_cause_v28"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


def _sql(rows: list[dict[str, Any]], columns: list[str]) -> str:
    parts = []
    for row_index, row in enumerate(rows):
        fields = [
            f'{_literal(row.get(column))} AS "{column}"' if row_index == 0 else _literal(row.get(column))
            for column in columns
        ]
        parts.append("SELECT " + ", ".join(fields))
    value = "\nUNION ALL\n".join(parts)
    sqlite3.connect(":memory:").execute(f"SELECT * FROM ({value}) LIMIT 1").fetchone()
    return value


def main() -> None:
    generated = datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds")
    diagnostics = json.loads((DIAG / "driver_metrics.json").read_text(encoding="utf-8"))
    external_raw = _rows(V29 / "external_metrics.csv")
    intervention_raw = diagnostics["input_intervention"]
    stage_raw = diagnostics["stage_response"]

    selected_models = {"Dimension-UNO", "SDF-UNO v14", "R2 v25", "Local-field SDF v29"}
    external_rows = [
        {
            "layout": {"left": "Left shift", "anchor": "Equal spacing", "right": "Right shift"}[row["case"]],
            "model": row["model"],
            "relative_l2_error_pct": float(row["relative_l2_error_pct"]),
            "teacher_shift_label_used": "No",
        }
        for row in external_raw if row["model"] in selected_models
    ]
    mode_labels = {
        "both": "Vacuum + local SDF",
        "vacuum_only": "Vacuum only",
        "coil_only": "Local SDF only",
        "neither": "Neither (anchor input)",
    }
    intervention_rows = [
        {
            "layout": {"left": "Left shift", "right": "Right shift"}[row["case"]],
            "input_path": mode_labels[row["mode"]],
            "response_norm_ratio": float(row["response_norm_ratio_pred_over_comsol"]),
            "direction_cosine": float(row["response_direction_cosine"]),
            "relative_l2_error_pct": float(row["relative_l2_error_pct"]),
            "fraction_of_full_v29": float(row["response_norm_fraction_of_full_v29"]),
        }
        for row in intervention_raw if row["case"] != "anchor"
    ]
    stage_labels = {
        "coil": "Local SDF field", "vacuum": "Vacuum field", "common": "Common field",
        "aphi": "Complex Aphi", "pabs": "Pabs", "profile": "ni/Te profile",
        "flux": "v29 Bohm flux", "comsol_flux": "COMSOL Bohm flux",
    }
    stage_rows = [
        {
            "stage": stage_labels[row["stage"]],
            "layout": "Left shift" if row["case"] == "left" else "Right shift",
            "response_relative_anchor_pct": float(row["response_relative_anchor_pct"]),
            "space": "input/latent/output",
        }
        for row in stage_raw
    ]
    options_rows = [
        {
            "priority": 1,
            "method": "Hard-constrained differentiable Maxwell layer",
            "genericity": "Very high",
            "mechanism": "Exact Jphi/source, complex Maxwell residual, boundary and Poynting balance",
            "target_gap": "Recover left/right field-response amplitude without new labels",
            "risk": "Requires COMSOL-consistent material and boundary definitions",
        },
        {
            "priority": 2,
            "method": "Implicit Maxwell-plasma equilibrium operator",
            "genericity": "Very high",
            "mechanism": "Solve Aphi ↔ conductivity(ne,Te) ↔ transport as a differentiable fixed point",
            "target_gap": "Remove one-way cascade bias and enforce self-consistency",
            "risk": "Convergence and implicit-gradient stability",
        },
        {
            "priority": 3,
            "method": "Conservative multiresolution transport operator",
            "genericity": "High",
            "mechanism": "Finite-volume/graph fluxes with refinement near coils, skin layer and wafer edge",
            "target_gap": "Resolve local gradients while preserving particle and energy balance",
            "risk": "Mesh construction and batching complexity",
        },
        {
            "priority": 4,
            "method": "Unlabelled-geometry physics collocation",
            "genericity": "High",
            "mechanism": "Apply PDE/BC/energy residuals to random valid coil perturbations without COMSOL targets",
            "target_gap": "Expand shape support without adding teacher structures",
            "risk": "Residual normalization and multi-scale optimization",
        },
    ]
    gates_rows = [
        {"gate": "EM amplitude", "metric": "Aphi/E/J shifted-minus-anchor norm", "pass_rule": "0.9–1.1 of reference physics on internal perturbation checks", "external_tuning": "No"},
        {"gate": "Maxwell consistency", "metric": "Normalized complex PDE + boundary residual", "pass_rule": "Perturbed geometries no worse than regular holdout envelope", "external_tuning": "No"},
        {"gate": "Energy closure", "metric": "Input power − integrated Pabs − boundary loss", "pass_rule": "Within calibrated existing-holdout tolerance", "external_tuning": "No"},
        {"gate": "Transport conservation", "metric": "Particle/energy flux imbalance", "pass_rule": "No systematic geometry-dependent drift", "external_tuning": "No"},
        {"gate": "Locked response", "metric": "Bohm delta norm and direction", "pass_rule": "Both shifts ratio 0.9–1.1 and cosine >0.95", "external_tuning": "Final once"},
    ]

    materialized = [
        ("external_data", "Reviewed external v29 comparison", "reports/icp_conference_materials/uno_local_field_operator_v29/external_metrics.csv", external_rows, ["layout", "model", "relative_l2_error_pct", "teacher_shift_label_used"]),
        ("intervention_data", "Reviewed v29 input intervention", "reports/icp_conference_materials/uno_local_field_drivers_v30/input_intervention.csv", intervention_rows, ["layout", "input_path", "response_norm_ratio", "direction_cosine", "relative_l2_error_pct", "fraction_of_full_v29"]),
        ("stage_data", "Reviewed v29 stage response", "reports/icp_conference_materials/uno_local_field_drivers_v30/stage_response.csv", stage_rows, ["stage", "layout", "response_relative_anchor_pct", "space"]),
        ("options_data", "Architecture option assessment", "reports/icp_conference_materials/uno_local_field_drivers_v30/SOURCE_NOTES.md", options_rows, ["priority", "method", "genericity", "mechanism", "target_gap", "risk"]),
        ("gates_data", "Proposed validation gates", "reports/icp_conference_materials/uno_local_field_drivers_v30/SOURCE_NOTES.md", gates_rows, ["gate", "metric", "pass_rule", "external_tuning"]),
    ]
    sources = [
        {
            "id": source_id, "label": label, "path": path,
            "query": {
                "language": "sql", "engine": "sqlite",
                "description": "Executable materialization of the reviewed bounded rows.",
                "sql": _sql(rows, columns), "executed_at": generated, "tables_used": [],
            },
        }
        for source_id, label, path, rows, columns in materialized
    ]
    sources.extend([
        {
            "id": "v30_diagnostic", "label": "v29 three-seed intervention diagnostics",
            "path": "reports/icp_conference_materials/uno_local_field_drivers_v30/driver_metrics.json",
            "query": {"language": "python", "description": "Freezes v29 weights and swaps shifted/anchor vacuum and local-SDF inputs without retraining.", "executed_at": generated},
        },
        {
            "id": "v28_root", "label": "Pre-v29 left-asymmetry root-cause audit",
            "path": "reports/icp_conference_materials/uno_left_asymmetry_root_cause_v28/root_cause_metrics.json",
            "query": {"language": "python", "description": "Prior audit of pooled SDF sensitivity, PCA coverage, and strict-stage response loss.", "executed_at": "2026-08-25"},
        },
        {"id": "pino", "label": "Physics-Informed Neural Operator", "href": "https://arxiv.org/abs/2111.03794"},
        {"id": "geofno", "label": "Fourier Neural Operator with Learned Deformations", "href": "https://arxiv.org/abs/2207.05209"},
        {"id": "deq", "label": "Deep Equilibrium Models", "href": "https://papers.nips.cc/paper/2019/hash/01386bd6d8e091c2ab4c7c7de644d37b-Abstract.html"},
    ])

    title = "局所場SDF v29が改善した理由と次の抜本的改良"
    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1, "surface": "report", "title": title,
            "description": "固定済みv29モデルへの介入診断と、非ナイーブな次期Maxwell–plasma演算子の設計判断。",
            "generatedAt": generated,
            "cards": [],
            "charts": [
                {
                    "id": "external", "title": "Locked COMSOL Bohm-profile error",
                    "subtitle": "Same operating point and three coil layouts; relative L2 error, lower is better.",
                    "type": "bar", "dataset": "external_errors", "sourceId": "external_data",
                    "valueFormat": "number",
                    "encodings": {
                        "x": {"field": "layout", "type": "nominal", "label": "Coil layout"},
                        "y": {"field": "relative_l2_error_pct", "type": "quantitative", "label": "Relative L2 error (%)"},
                        "color": {"field": "model", "type": "nominal", "label": "Model"},
                        "tooltip": [{"field": "teacher_shift_label_used", "type": "nominal", "label": "Shift labels in training"}],
                    },
                    "yAxisTitle": "Relative L2 error (%)",
                },
                {
                    "id": "intervention", "title": "Input-path intervention response magnitude",
                    "subtitle": "Predicted shifted-minus-anchor norm divided by COMSOL; ideal is 1.",
                    "type": "bar", "dataset": "interventions", "sourceId": "intervention_data",
                    "valueFormat": "number",
                    "encodings": {
                        "x": {"field": "layout", "type": "nominal", "label": "Coil layout"},
                        "y": {"field": "response_norm_ratio", "type": "quantitative", "label": "Predicted / COMSOL response norm"},
                        "color": {"field": "input_path", "type": "nominal", "label": "Shifted input path"},
                        "tooltip": [
                            {"field": "direction_cosine", "type": "quantitative", "label": "Direction cosine"},
                            {"field": "relative_l2_error_pct", "type": "quantitative", "label": "Profile error (%)"},
                            {"field": "fraction_of_full_v29", "type": "quantitative", "label": "Fraction of full-v29 response"},
                        ],
                    },
                    "yAxisTitle": "Response norm ratio",
                },
                {
                    "id": "stages", "title": "Stage response relative to the equal-spacing anchor",
                    "subtitle": "Within-stage response norm; spaces differ, so compare left/right preservation rather than absolute scale across stages.",
                    "type": "bar", "dataset": "stage_response", "sourceId": "stage_data",
                    "valueFormat": "number",
                    "encodings": {
                        "x": {"field": "stage", "type": "nominal", "label": "Model stage"},
                        "y": {"field": "response_relative_anchor_pct", "type": "quantitative", "label": "Response / anchor norm (%)"},
                        "color": {"field": "layout", "type": "nominal", "label": "Coil layout"},
                    },
                    "yAxisTitle": "Shift response relative to anchor (%)",
                },
            ],
            "tables": [
                {
                    "id": "options", "title": "Non-naive improvement options",
                    "subtitle": "Prioritized by direct connection to the remaining amplitude error and reuse across geometry changes.",
                    "dataset": "options", "sourceId": "options_data",
                    "defaultSort": {"field": "priority", "direction": "asc"},
                    "columns": [
                        {"field": "priority", "label": "Priority", "format": "number"},
                        {"field": "method", "label": "Method", "type": "text"},
                        {"field": "genericity", "label": "Generality", "type": "text"},
                        {"field": "mechanism", "label": "Mechanism", "type": "text"},
                        {"field": "target_gap", "label": "Target gap", "type": "text"},
                        {"field": "risk", "label": "Main risk", "type": "text"},
                    ],
                },
                {
                    "id": "gates", "title": "Validation gates before another locked external read",
                    "subtitle": "Physics and internal perturbation checks lead; external COMSOL remains final-only.",
                    "dataset": "gates", "sourceId": "gates_data",
                    "defaultSort": {"field": "gate", "direction": "asc"},
                    "columns": [
                        {"field": "gate", "label": "Gate", "type": "text"},
                        {"field": "metric", "label": "Metric", "type": "text"},
                        {"field": "pass_rule", "label": "Pass rule", "type": "text"},
                        {"field": "external_tuning", "label": "External tuning", "type": "text"},
                    ],
                },
            ],
            "sources": sources,
            "blocks": [
                {"id": "title", "type": "markdown", "body": f"# {title}"},
                {"id": "summary", "type": "markdown", "sourceId": "v30_diagnostic", "body": "## 技術要約\n\n**まだ大きな改善余地がありますが、次に触るべき場所はSDFネットワークの容量ではありません。** 固定済みv29への入力介入では、移動後の真空場だけで完全なv29応答の91.3%（左）・94.6%（右）が再現されました。局所SDFだけの寄与は8.7%・8.5%です。v29が良くなった主因は、位置依存の電磁場をPCAで潰さず、複素Aphi・Pabs・真空場を空間分布のままプラズマ段へ渡したことです。次は、複素Maxwell方程式・境界条件・電力収支をモデル内部で満たし、導電率とプラズマ輸送を固定点として自己無撞着に解く構成が最も本質的です。"},
                {"id": "improvement", "type": "markdown", "sourceId": "external_data", "body": "## 改善は左右両方・全seedで再現した\n\n局所場SDF v29の外部Bohm-profile誤差は左3.25%、等間隔1.23%、右3.05%です。従来SDFは左12.06%・右7.95%、R2 v25は左9.33%・右5.88%でした。内部testも3 seed平均1.424%であり、外部ケースだけに偶然合った結果ではありません。"},
                {"id": "external_chart", "type": "chart", "chartId": "external"},
                {"id": "cause", "type": "markdown", "sourceId": "v30_diagnostic", "body": "## 最大の改善要因は真空場を全空間で保持したこと\n\n入力介入では、真空場だけを移動後の値へ変えると左応答の91.3%、右応答の94.6%を再現しました。局所SDFだけでは8～9%です。ただし局所SDFは誤差を左3.82%から3.25%、右3.63%から3.05%へ補正しており、不要ではありません。**主経路は解析的真空場、SDFは境界・局所形状の補正経路**と解釈するのが妥当です。これは介入に基づく診断であり、学習因果効果の厳密な加法分解ではありません。"},
                {"id": "intervention_chart", "type": "chart", "chartId": "intervention"},
                {"id": "architecture_cause", "type": "markdown", "sourceId": "v28_root", "body": "## v29は旧モデルの三つの情報損失を同時に外した\n\n旧モデルでは、中央コイル移動に対する大域SDF埋め込み変化が0.015%まで縮退し、通常配置PCAへの外部非対称磁場差分投影はrank 32で64～70%の再構成誤差を残しました。さらにPabsだけを受けるプラズマ段が左応答を抑制しました。v29は、空間per-coil特徴、PCAなしの44×60場、Aphi・Pabs・真空場の下流直結、勾配損失を同時に導入したため、位置情報を最終Bohmまで保てました。"},
                {"id": "stage_chart", "type": "chart", "chartId": "stages"},
                {"id": "remaining", "type": "markdown", "sourceId": "v30_diagnostic", "body": "## 残差は電磁場―輸送の振幅と自己無撞着性にある\n\n方向cosは左0.986・右0.993ですが、変化量はCOMSOLの0.753・0.815です。つまり位相・空間方向はほぼ正しく、振幅が20～25%不足しています。左では正解anchorにv29差分だけを加えても2.85%の誤差が残り、v29 anchorに正解差分を加えると1.18%です。したがって残差の中心はanchor精度ではなく、形状変化に対する場・輸送応答の振幅です。"},
                {"id": "scope", "type": "markdown", "body": "## 診断範囲と指標\n\n対象は既存359教師ケース、固定structure split 287/36/36、学習済みv29の3 seedです。介入では外部左・等間隔・右入力について、コイルSDFと解析的真空場を個別にshift/anchorへ差し替えました。再学習、重み選択、外部結果を使ったハイパーパラメータ調整は行っていません。応答量比は `||prediction_shift − prediction_anchor|| / ||COMSOL_shift − COMSOL_anchor||`、方向は両差分のcos類似度です。"},
                {"id": "model", "type": "markdown", "body": "## 推奨する次期モデル\n\n`continuous coil source Jphi → differentiable complex Maxwell solve → Aphi,E,J → deterministic Pabs → conservative plasma transport → ne,Te → update conductivity → fixed point`\n\n第一段階ではv29の輸送ヘッドを残し、Maxwell層だけをhard-constrained化します。第二段階で導電率・衝突周波数・拡散反応係数を学習対象とし、Maxwell場とni/Teを暗黙固定点で結びます。PINOは教師データとPDE残差を異なる解像度で併用する枠組み、Geo-FNOは一般形状を扱う演算子、DEQは固定点への暗黙微分という設計根拠を与えます。"},
                {"id": "options_note", "type": "markdown", "body": "## 優先順位は物理制約、自己無撞着化、保存的離散化\n\nモデル幅、epoch、PCA次数、手作業の損失係数調整は今回の残差機構を直接修正しません。下表は、間隔・サイズ・高さ・個数の変更へ同じ原理で適用できるかを優先しています。"},
                {"id": "options_table", "type": "table", "tableId": "options"},
                {"id": "method", "type": "markdown", "body": "## 学習と検証方法\n\n既存COMSOL教師には場・Bohmの教師損失を使い、任意の未ラベル有効形状にはMaxwell残差、境界条件、Poynting収支、粒子・電子エネルギー残差だけを適用します。形状摂動はCOMSOL教師の水増しではなく、物理残差のcollocation点として使用します。複数損失は固定巨大係数ではなく、制約付き最適化または勾配釣り合いで管理します。"},
                {"id": "limitations", "type": "markdown", "body": "## 限界と不確実性\n\nv29の改善要因は入力介入で強く支持されますが、各経路は非線形に相互作用するため91～95%と8～9%を単純加算できません。外部非対称COMSOLは左右各1構造であり、広い未知形状領域の統計保証ではありません。推奨する固定点モデルも、このICPデータでまだ学習検証されていない設計仮説です。"},
                {"id": "gates_note", "type": "markdown", "body": "## 次の外部評価前に物理ゲートを固定する\n\n左ケースを見ながら調整するのではなく、内部holdoutと未ラベル形状の物理残差で構成を確定します。下のゲートを通過した一つの構成だけをロック済み外部ケースへ適用します。"},
                {"id": "gates_table", "type": "table", "tableId": "gates"},
                {"id": "next", "type": "markdown", "body": "## 推奨する実装順序\n\n1. v29の空間per-coil・全場経路を固定する。\n2. 解析的真空場を初期値とする微分可能複素Maxwell層を実装する。\n3. Maxwell・境界・Poynting残差だけで未ラベル形状感度を検証する。\n4. 保存的な粒子・電子エネルギー輸送ヘッドへ置換する。\n5. 最後に導電率との固定点結合を追加する。\n\nこの順序なら、改善がMaxwell振幅、輸送保存性、自己無撞着性のどこから来たかを内部評価だけで切り分けられます。"},
                {"id": "questions", "type": "markdown", "body": "## 残る確認事項\n\n- COMSOLと同一の複素導電率・外部境界・励起電流条件を再現できるか。\n- 44×60で不足するskin layerとwafer edgeをどの保存的メッシュで解くか。\n- 固定点写像を収縮的に保ち、形状外挿で発散させない制約をどう置くか。\n- 外部左右以外のサイズ・高さ・個数変更では同じ場経路支配が成り立つか。"},
            ],
        },
        "snapshot": {
            "version": 1, "generatedAt": generated, "status": "ready", "accessIssues": [],
            "datasets": {
                "external_errors": external_rows,
                "interventions": intervention_rows,
                "stage_response": stage_rows,
                "options": options_rows,
                "gates": gates_rows,
            },
        },
        "sources": sources,
        "package_info": {"kind": "technical_report", "audience": "technical", "generated_at": generated},
    }
    (DIAG / "artifact.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    notes = """# Source notes

- Audience: technical; delivery mode: MCP app report.
- Required structure mapping: title, technical summary, evidence, definitions, intervention method, model specification, limitations, next steps, and further questions are all visible blocks.
- Chart map: external error (grouped comparison bar), input intervention (grouped benchmark bar), stage response (grouped stage bar).
- The intervention chart uses only two intentional external structures; a scatter or trend would be underpowered and misleading.
- No model retraining or external-case tuning was performed in v30.
- The paper links support the general method families; the ranking for this ICP case is an inference from the local intervention evidence.
"""
    (DIAG / "SOURCE_NOTES.md").write_text(notes, encoding="utf-8")
    print(DIAG / "artifact.json")


if __name__ == "__main__":
    main()
