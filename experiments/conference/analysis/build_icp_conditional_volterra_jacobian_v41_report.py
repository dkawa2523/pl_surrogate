#!/usr/bin/env python3
"""Build the canonical technical-report artifact for isolated v41-CVJ-U."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "reports/icp_conference_materials/uno_conditional_volterra_jacobian_v41"
CVJ_PATH = REPORT / "evaluation_summary.json"
K1_PATH = REPORT / "k1_ablation/evaluation_summary.json"
ARRAYS_PATH = REPORT / "comparison_arrays.npz"
V38_PATH = ROOT / "reports/icp_conference_materials/uno_shared_coil_lowrank_v38/evaluation_summary.json"
DIAGNOSTIC_PATH = ROOT / "reports/icp_conference_materials/uno_v38_radical_design_v41/diagnostics.json"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean_internal(summary: dict, model: str, split: str, key: str) -> float:
    values = [float(row[key]) for row in summary["internal_metrics"] if row["model"] == model and row["split"] == split]
    return float(np.mean(values))


def _source(source_id: str, label: str, path: str, sql: str, tables: list[str]) -> dict:
    return {
        "id": source_id,
        "label": label,
        "path": path,
        "query": {
            "language": "sql",
            "engine": "sqlite",
            "description": label,
            "sql": sql,
            "executed_at": "2026-08-29T17:20:00+09:00",
            "tables_used": tables,
        },
    }


def _union_sql(rows: list[dict], columns: list[str]) -> str:
    selects: list[str] = []
    for index, row in enumerate(rows):
        fields: list[str] = []
        for column in columns:
            value = row[column]
            if isinstance(value, bool):
                rendered = "1" if value else "0"
            elif isinstance(value, (int, float)):
                rendered = repr(float(value))
            else:
                rendered = "'" + str(value).replace("'", "''") + "'"
            fields.append(f"{rendered} AS {column}" if index == 0 else rendered)
        selects.append(("SELECT " if index == 0 else "UNION ALL SELECT ") + ",".join(fields))
    return "\n".join(selects)


def main() -> None:
    cvj = _read(CVJ_PATH)
    k1 = _read(K1_PATH)
    v38 = _read(V38_PATH)
    diagnostics = _read(DIAGNOSTIC_PATH)
    with np.load(ARRAYS_PATH, allow_pickle=False) as stored:
        radius = np.asarray(stored["radial_centers"], dtype=float)
        truth = np.asarray(stored["comsol"], dtype=float)
        dimension = np.repeat(np.asarray(stored["dimension"], dtype=float)[None], 3, axis=0)
        sdf_v38 = np.asarray(stored["sdf_v38"], dtype=float)
        cvj_v41 = np.asarray(stored["cvj_v41"], dtype=float)
        lower = np.asarray(stored["cvj_v41_interval_lower"], dtype=float)
        upper = np.asarray(stored["cvj_v41_interval_upper"], dtype=float)

    external_gain: list[dict] = []
    external_l2: list[dict] = []
    for case_key, case_label in (("mild", "Mild"), ("strong", "Strong")):
        external_gain.extend(
            [
                {"case": case_label, "model": "SDF v38", "response_gain": cvj["external_comparison"][case_key]["v38_gain"], "ideal": 1.0},
                {"case": case_label, "model": "K1-only", "response_gain": k1["external_comparison"][case_key]["v41_gain"], "ideal": 1.0},
                {"case": case_label, "model": "CVJ v41", "response_gain": cvj["external_comparison"][case_key]["v41_gain"], "ideal": 1.0},
            ]
        )
        external_l2.extend(
            [
                {"case": case_label, "model": "SDF v38", "relative_l2_pct": cvj["external_comparison"][case_key]["v38_l2_pct"]},
                {"case": case_label, "model": "K1-only", "relative_l2_pct": k1["external_comparison"][case_key]["v41_l2_pct"]},
                {"case": case_label, "model": "CVJ v41", "relative_l2_pct": cvj["external_comparison"][case_key]["v41_l2_pct"]},
            ]
        )

    internal_gain: list[dict] = []
    for split in ("val", "test"):
        internal_gain.extend(
            [
                {"split": split, "model": "SDF v38", "pair_response_gain": _mean_internal(cvj, "SDF v38", split, "pair_response_gain_median")},
                {"split": split, "model": "K1-only", "pair_response_gain": _mean_internal(k1, "CVJ v41", split, "pair_response_gain_median")},
                {"split": split, "model": "CVJ v41", "pair_response_gain": _mean_internal(cvj, "CVJ v41", split, "pair_response_gain_median")},
            ]
        )

    profiles: dict[str, list[dict]] = {}
    for case_index, case_label in ((1, "Mild"), (2, "Strong")):
        rows: list[dict] = []
        for radius_value, truth_value, dim_value, v38_value, v41_value, lo_value, hi_value in zip(
            radius,
            truth[case_index],
            dimension[case_index],
            sdf_v38[case_index],
            cvj_v41[case_index],
            lower[case_index],
            upper[case_index],
            strict=True,
        ):
            for model, value in (
                ("COMSOL", truth_value),
                ("Dimension-UNO", dim_value),
                ("SDF v38", v38_value),
                ("CVJ v41", v41_value),
            ):
                rows.append(
                    {
                        "case": case_label,
                        "radius_cm": float(radius_value),
                        "model": model,
                        "bohm_flux": float(value),
                        "v41_lower": float(lo_value),
                        "v41_upper": float(hi_value),
                    }
                )
        profiles[case_label.lower()] = rows

    uncertainty_rows = [
        {
            "case": "Mild" if row["case"] == "height_gradient_mild" else "Strong",
            "design_coverage": float(row["design_coverage"]),
            "nullspace_fraction": float(row["nullspace_fraction"]),
            "pointwise_comsol_coverage": float(row["pointwise_comsol_coverage"]),
            "median_relative_half_width_pct": float(row["median_relative_half_width_pct"]),
        }
        for row in cvj["uncertainty"]["interval_rows"]
        if row["case"] != "anchor"
    ]

    gates = [
        {
            "gate_order": 1,
            "gate": "Anchor preservation",
            "required": "v38を数式上固定",
            "observed": f"L2 {cvj['anchor']['v41_l2_pct']:.4f}% = v38 {cvj['anchor']['v38_l2_pct']:.4f}%",
            "result": "PASS",
        },
        {
            "gate_order": 2,
            "gate": "Internal family holdout",
            "required": "v38から25%以上改善",
            "observed": "val +19%、test -6%（pair gain中央値）",
            "result": "FAIL",
        },
        {
            "gate_order": 3,
            "gate": "External response",
            "required": "Mild/Strongともgain 0.60以上",
            "observed": f"{cvj['decision_gate']['mild_gain']:.3f} / {cvj['decision_gate']['strong_gain']:.3f}",
            "result": "FAIL",
        },
        {
            "gate_order": 4,
            "gate": "External L2",
            "required": "各ケースでv38から20%以上低減",
            "observed": "両ケースで僅かに悪化",
            "result": "FAIL",
        },
        {
            "gate_order": 5,
            "gate": "Useful uncertainty",
            "required": "校正され、構造差より十分狭い",
            "observed": "半幅約8%、真値構造差2.9%/5.9%より広い",
            "result": "FAIL",
        },
    ]

    crossfit_rows = []
    for row in cvj["condition_crossfit"]["folds_detail"]:
        crossfit_rows.append(
            {
                "fold": int(row["fold"]),
                "held_structures": int(row["held_structure_count"]),
                "within_rmse": float(row["within_rmse"]),
                "within_truth_rms": float(row["within_truth_rms"]),
                "explained_fraction_proxy": float(1.0 - row["within_rmse"] / row["within_truth_rms"]),
            }
        )

    source_eval = _source(
        "v41_evaluation",
        "isolated v41 evaluation summary",
        "reports/icp_conference_materials/uno_conditional_volterra_jacobian_v41/evaluation_summary.json",
        _union_sql(external_gain, ["case", "model", "response_gain", "ideal"]),
        [
            "reports/icp_conference_materials/uno_conditional_volterra_jacobian_v41/evaluation_summary.json",
            "reports/icp_conference_materials/uno_conditional_volterra_jacobian_v41/k1_ablation/evaluation_summary.json",
            "reports/icp_conference_materials/uno_shared_coil_lowrank_v38/evaluation_summary.json",
        ],
    )
    source_profiles = _source(
        "v41_profiles",
        "saved COMSOL, v38, and v41 Bohm profiles",
        "reports/icp_conference_materials/uno_conditional_volterra_jacobian_v41/comparison_arrays.npz",
        _union_sql(profiles["mild"], ["case", "radius_cm", "model", "bohm_flux", "v41_lower", "v41_upper"]),
        ["reports/icp_conference_materials/uno_conditional_volterra_jacobian_v41/comparison_arrays.npz"],
    )
    source_diagnostics = _source(
        "v41_diagnostics",
        "v38 structural identifiability audit",
        "reports/icp_conference_materials/uno_v38_radical_design_v41/diagnostics.json",
        "SELECT 60 AS structures, 0 AS individual_height_teacher_rank, 0.8575725960799588 AS mild_single_coil_field_coverage, 0.9260145741455195 AS strong_single_coil_field_coverage",
        ["reports/icp_conference_materials/uno_v38_radical_design_v41/diagnostics.json"],
    )

    charts = [
        {
            "id": "external_gain",
            "title": "外部高さ変化の応答量比",
            "subtitle": "Mild/Strong、理想1.00。3 seed ensemble。",
            "type": "bar",
            "dataset": "external_gain",
            "sourceId": "v41_evaluation",
            "palette": {"kind": "categorical"},
            "encodings": {
                "x": {"field": "case", "type": "nominal", "label": "高さケース"},
                "y": {"field": "response_gain", "type": "quantitative", "label": "予測変化量 / COMSOL変化量"},
                "color": {"field": "model", "type": "nominal", "label": "モデル"},
            },
            "yAxisTitle": "応答量比（理想1.00）",
        },
        {
            "id": "internal_gain",
            "title": "内部family holdoutの構造応答量比",
            "subtitle": "各seed内の全構造pair中央値を3 seed平均。",
            "type": "bar",
            "dataset": "internal_gain",
            "sourceId": "v41_evaluation",
            "palette": {"kind": "categorical"},
            "encodings": {
                "x": {"field": "split", "type": "nominal", "label": "split"},
                "y": {"field": "pair_response_gain", "type": "quantitative", "label": "予測pair変化量 / 正解pair変化量"},
                "color": {"field": "model", "type": "nominal", "label": "モデル"},
            },
            "yAxisTitle": "構造pair応答量比",
        },
        {
            "id": "mild_profile",
            "title": "Mild高さ変化のBohmフラックス",
            "subtitle": "コイル高さoffset −0.25 / 0 / +0.25 cm、20半径点。",
            "type": "line",
            "dataset": "mild_profile",
            "sourceId": "v41_profiles",
            "palette": {"kind": "categorical"},
            "encodings": {
                "x": {"field": "radius_cm", "type": "quantitative", "label": "wafer radius r (cm)"},
                "y": {"field": "bohm_flux", "type": "quantitative", "label": "Bohm flux (m^-2 s^-1)"},
                "color": {"field": "model", "type": "nominal", "label": "モデル"},
            },
        },
        {
            "id": "strong_profile",
            "title": "Strong高さ変化のBohmフラックス",
            "subtitle": "コイル高さoffset −0.50 / 0 / +0.50 cm、20半径点。",
            "type": "line",
            "dataset": "strong_profile",
            "sourceId": "v41_profiles",
            "palette": {"kind": "categorical"},
            "encodings": {
                "x": {"field": "radius_cm", "type": "quantitative", "label": "wafer radius r (cm)"},
                "y": {"field": "bohm_flux", "type": "quantitative", "label": "Bohm flux (m^-2 s^-1)"},
                "color": {"field": "model", "type": "nominal", "label": "モデル"},
            },
        },
    ]

    tables = [
        {
            "id": "gates",
            "title": "事前固定した合格・停止条件",
            "subtitle": "外部stress testによるcheckpoint・seed・係数選択は行っていない。",
            "dataset": "gates",
            "sourceId": "v41_evaluation",
            "defaultSort": {"field": "gate_order", "direction": "asc"},
            "columns": [
                {"field": "gate_order", "label": "順", "format": "number"},
                {"field": "gate", "label": "評価", "type": "text"},
                {"field": "required", "label": "合格条件", "type": "text"},
                {"field": "observed", "label": "観測結果", "type": "text"},
                {"field": "result", "label": "判定", "type": "text"},
            ],
        },
        {
            "id": "crossfit",
            "title": "運転条件cross-fit診断",
            "subtitle": "各foldでheld structure内変動を予測。1−RMSE/RMSは0付近で、条件効果は安定に分離できていない。",
            "dataset": "crossfit",
            "sourceId": "v41_evaluation",
            "defaultSort": {"field": "fold", "direction": "asc"},
            "columns": [
                {"field": "fold", "label": "fold", "format": "number"},
                {"field": "held_structures", "label": "held構造数", "format": "number"},
                {"field": "within_rmse", "label": "within RMSE", "format": "number"},
                {"field": "within_truth_rms", "label": "truth RMS", "format": "number"},
                {"field": "explained_fraction_proxy", "label": "1−RMSE/RMS", "format": "number"},
            ],
        },
        {
            "id": "uncertainty",
            "title": "構造null-spaceと予測区間",
            "subtitle": "区間半幅が対象構造差より広いため、coverageだけでは合格としない。",
            "dataset": "uncertainty",
            "sourceId": "v41_evaluation",
            "defaultSort": {"field": "case", "direction": "asc"},
            "columns": [
                {"field": "case", "label": "ケース", "type": "text"},
                {"field": "design_coverage", "label": "設計空間被覆", "format": "number"},
                {"field": "nullspace_fraction", "label": "null-space比率", "format": "number"},
                {"field": "pointwise_comsol_coverage", "label": "20点coverage", "format": "number"},
                {"field": "median_relative_half_width_pct", "label": "区間半幅中央値(%)", "format": "number"},
            ],
        },
    ]

    mild_gain = float(cvj["decision_gate"]["mild_gain"])
    strong_gain = float(cvj["decision_gate"]["strong_gain"])
    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": "isolated v41-CVJ-U 試験結果",
            "description": "v38を固定基準に、条件付きVolterra–Jacobian作用素を359既存ケースだけで学習・評価した技術報告。",
            "generatedAt": "2026-08-29T17:20:00+09:00",
            "cards": [],
            "charts": charts,
            "tables": tables,
            "sources": [source_eval, source_profiles, source_diagnostics],
            "blocks": [
                {"id": "title", "type": "markdown", "body": "# isolated v41-CVJ-U 試験結果"},
                {"id": "summary", "type": "markdown", "body": f"## 技術要約\n\n**判定は停止です。** v41はv38 anchorを保持しましたが、外部応答量比はMild {mild_gain:.3f}、Strong {strong_gain:.3f}で、v38の0.430/0.428を超えず、事前条件0.60にも届きませんでした。K1-onlyも0.418/0.419で同じplateauです。一次和、二体項、条件gateを追加しても個別高さ応答を同定できないため、同系列の容量・loss調整は続けません。", "sourceId": "v41_evaluation"},
                {"id": "external_intro", "type": "markdown", "body": "## 外部応答はv38を上回らなかった\n\nCVJはv37が持つ構造応答を保持し、その上へ学習補正を加えています。それでも応答量比はv38よりMildで0.014、Strongで0.010低下しました。direction cosineは0.991/0.993と方向は維持しましたが、問題だった振幅は改善していません。", "sourceId": "v41_evaluation"},
                {"id": "external_chart", "type": "chart", "chartId": "external_gain"},
                {"id": "profile_intro", "type": "markdown", "body": "## 空間分布でも差はほぼ見えない\n\nMild/Strongともv41はv38に重なり、COMSOLへの距離を縮めていません。二つのline chartは変形強度が異なるため分けています。上段の00静的図では同じ比較にコイル配置と90%区間も重ねています。", "sourceId": "v41_profiles"},
                {"id": "mild_chart", "type": "chart", "chartId": "mild_profile"},
                {"id": "strong_chart", "type": "chart", "chartId": "strong_profile"},
                {"id": "internal_intro", "type": "markdown", "body": "## 内部改善はsplit間で再現しなかった\n\nCVJの構造pair gainはvalで0.219→0.261へ19%改善しましたが、事前条件25%未満です。testでは0.369→0.348へ低下しました。K1-onlyもval改善・test悪化で、共有単コイルkernelが未知差動modeへ安定して移っていません。", "sourceId": "v41_evaluation"},
                {"id": "internal_chart", "type": "chart", "chartId": "internal_gain"},
                {"id": "scope", "type": "markdown", "body": "## 評価範囲と指標\n\n教師は359 COMSOLケース・60構造、train/val/test構造数は48/6/6です。応答量比はanchorからの予測差分normをCOMSOL差分normで割った値、理想は1.00です。外部高さ3ケースは学習・checkpoint・seed・校正に使っていませんが、過去に繰り返し観察済みのdevelopment stress testであり、未使用最終testではありません。", "sourceId": "v41_diagnostics"},
                {"id": "method", "type": "markdown", "body": "## 実装した作用素\n\n入力は各コイルの全領域解析場 (Aφ, Br, Bz) から得たtrain-only PCA score 96成分と、符号・位置・広がりmoment 21成分です。作用素は共有一次項 ΣK₁[φᵢ,p] と低rank対称二体項 ΣK₂[φᵢ,φⱼ,p] にhard factorizationし、コイル順序不変です。359ケースを平均せず、運転条件効果をstructure-group 5-fold cross-fitで除去しました。外部ではv38 anchor＋v37構造差分＋v41補正差分として復元しています。"},
                {"id": "crossfit_intro", "type": "markdown", "body": "## 条件効果も構造から安定分離できなかった\n\n5-fold中4 foldでwithin RMSEはtruth RMSの91–100%、1 foldでは106%でした。359/359のraw条件が一意で、構造間の同一条件対がないため、case-level化だけでは条件依存Jacobianを識別できません。", "sourceId": "v41_evaluation"},
                {"id": "crossfit_table", "type": "table", "tableId": "crossfit"},
                {"id": "uncertainty_intro", "type": "markdown", "body": "## 不確かさは失敗を正しく広く示したが、点予測には使えない\n\n外部設計被覆は0.65–0.67、null-space比率は0.74–0.76でした。split-conformal区間はMildの20/20点、Strongの18/20点を包含しましたが、相対半幅中央値は約8%で、COMSOLの構造差2.9%/5.9%より広いです。したがってcoverageを成功とは数えません。", "sourceId": "v41_evaluation"},
                {"id": "uncertainty_table", "type": "table", "tableId": "uncertainty"},
                {"id": "gates_intro", "type": "markdown", "body": "## 事前ゲートはanchor以外不合格\n\n外部値に合わせたgain係数、seed選択、head補正は行っていません。停止判定は事前に固定した閾値をそのまま適用しています。", "sourceId": "v41_evaluation"},
                {"id": "gates_table", "type": "table", "tableId": "gates"},
                {"id": "limitations", "type": "markdown", "body": "## 結論が示す範囲\n\nこの結果はVolterra表現一般やSDFの記述能力を否定しません。否定されたのは、全60教師構造で個別高さmode rankが0のまま、共有一次kernelと低rank二体kernelだけから外部振幅を一意に回復できるという仮説です。入力単コイル場と出力応答形状は表現可能でも、その間の差動Jacobianは教師損失から識別できません。", "sourceId": "v41_diagnostics"},
                {"id": "next", "type": "markdown", "body": "## 推奨する次の判断\n\n- v41の層数、rank、loss重み、外部gainを調整しない。\n- v38を現時点の点精度baselineとして保持する。\n- 学会主張は『SDFは未知構造を入力として区別・記述できる』と『その応答振幅が教師から同定されている』を分離する。\n- 追加教師・PDE制約を使わない条件を維持するなら、点予測改善ではなく構造mode coverageと不確かさを主評価に切り替える。"},
                {"id": "questions", "type": "markdown", "body": "## 残る問い\n\n- 個別変形教師rank 0の条件で、振幅を一意化できる追加仮定は何か。\n- 学会では点精度ではなく、入力表現可能範囲と応答同定可能範囲を二層で示すべきか。\n- 物理式制約を将来導入するとき、差動Jacobianのどのnull-spaceを縮められるか。"},
            ],
        },
        "snapshot": {
            "version": 1,
            "status": "ready",
            "generatedAt": "2026-08-29T17:20:00+09:00",
            "datasets": {
                "external_gain": external_gain,
                "external_l2": external_l2,
                "internal_gain": internal_gain,
                "mild_profile": profiles["mild"],
                "strong_profile": profiles["strong"],
                "uncertainty": uncertainty_rows,
                "gates": gates,
                "crossfit": crossfit_rows,
            },
            "access_issues": [],
        },
        "sources": [source_eval, source_profiles, source_diagnostics],
    }
    (REPORT / "artifact.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORT / "SOURCE_NOTES.md").write_text(
        "# Source notes\n\n"
        "- Primary benchmark: frozen v38 evaluation summary and arrays.\n"
        "- Candidate: three CVJ seeds and three K1-only seeds; checkpoint selection used internal val only.\n"
        "- External cases were not used for fitting, checkpoint selection, seed selection, or calibration.\n"
        "- The external cases are a previously observed development stress test, not a pristine final test.\n"
        "- Chart map: external response (grouped bar); internal response (grouped bar); Mild/Strong spatial profiles (two line charts because deformation magnitude differs).\n"
        "- Static 00 plot adds coil geometry and conformal interval; HTML uses native artifact charts for portable rendering.\n",
        encoding="utf-8",
    )
    (REPORT / "DESIGN.md").write_text(
        "# Design\n\n"
        "- Audience: technical; answer-first negative pilot report.\n"
        "- Reading order: verdict, external response, spatial evidence, internal validation, method, uncertainty, gates, next decision.\n"
        "- Palette: hard two-root cap (blue v38, orange v41) plus charcoal COMSOL and grey Dimension.\n"
        "- Charts: grouped bars start at zero; profile lines retain identical radius grain and units.\n"
        "- Non-color distinction: model names, grouping, and semantic fallback tables.\n",
        encoding="utf-8",
    )
    comparison = {
        "decision": cvj["decision_gate"]["decision"],
        "external_gain": external_gain,
        "external_l2": external_l2,
        "internal_gain": internal_gain,
        "gates": gates,
        "condition_crossfit": crossfit_rows,
        "uncertainty": uncertainty_rows,
        "verified_dataset": diagnostics["dataset"],
    }
    (REPORT / "comparison_summary.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    with (REPORT / "comparison_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case", "model", "response_gain", "ideal"])
        writer.writeheader()
        writer.writerows(external_gain)
    print(json.dumps({"decision": comparison["decision"], "artifact": str(REPORT / "artifact.json")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
