"""Build a portable technical report for non-naive Bohm accuracy improvements."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/icp_conference_materials/uno_bohm_accuracy_improvement_v24"
EVIDENCE = OUT / "evidence"
SNAPSHOT = OUT / "source_snapshot"


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _float_rows(rows: list[dict[str, str]], fields: tuple[str, ...]) -> list[dict[str, object]]:
    converted: list[dict[str, object]] = []
    for row in rows:
        item: dict[str, object] = dict(row)
        for field in fields:
            item[field] = float(row[field])
        converted.append(item)
    return converted


def _source(
    source_id: str,
    label: str,
    *,
    path: str | None = None,
    href: str | None = None,
    description: str,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": source_id,
        "label": label,
        "query": {
            "language": "python" if path else "document",
            "description": description,
            "executed_at": "2026-08-25T16:00:00+09:00",
        },
    }
    if path:
        payload["path"] = path
    if href:
        payload["href"] = href
        payload["query"]["url"] = href  # type: ignore[index]
    return payload


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)

    source_files = {
        "v14_wafer_summary.csv": (
            ROOT
            / "reports/icp_conference_materials/uno_structure_target_retrained_v14"
            / "raw_comparison/wafer_summary.csv"
        ),
        "v14_retraining_summary.json": (
            ROOT
            / "reports/icp_conference_materials/uno_structure_target_retrained_v14"
            / "retraining_summary.json"
        ),
        "v21_magnetic_metrics.csv": (
            ROOT
            / "reports/icp_conference_materials/uno_sdf_magnetic_field_v21"
            / "magnetic_metrics.csv"
        ),
        "v21_evaluation_summary.json": (
            ROOT
            / "reports/icp_conference_materials/uno_sdf_magnetic_field_v21"
            / "evaluation_summary.json"
        ),
        "physics_intermediate_screening.csv": EVIDENCE / "physics_intermediate_screening.csv",
        "physics_intermediate_screening.json": EVIDENCE / "physics_intermediate_screening.json",
        "v15_feasibility_summary.json": (
            ROOT
            / "reports/icp_conference_materials/uno_sdf_retraining_feasibility_v15"
            / "feasibility_summary.json"
        ),
        "vacuum_field_summary.json": (
            ROOT
            / "data/outputs_icp_stage4_enriched_360_csv_npz_vacuum_field_v1"
            / "conversion_summary.json"
        ),
    }
    for name, source in source_files.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        target = SNAPSHOT / name
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)

    v14_rows = _csv(SNAPSHOT / "v14_wafer_summary.csv")
    v14 = {row["case"]: row for row in v14_rows}
    screening = _float_rows(
        _csv(SNAPSHOT / "physics_intermediate_screening.csv"),
        (
            "feature_count",
            "selected_ridge_penalty",
            "validation_mean_profile_rel_l2_pct",
            "test_mean_profile_rel_l2_pct",
            "test_median_profile_rel_l2_pct",
            "test_p90_profile_rel_l2_pct",
            "test_case_count",
            "test_rank",
        ),
    )
    magnetic = _float_rows(
        _csv(SNAPSHOT / "v21_magnetic_metrics.csv"),
        (
            "physical_relative_l2_pct",
            "truth_change_relative_anchor_pct",
            "sdf_delta_error_relative_truth_pct",
            "sdf_delta_cosine",
            "sdf_to_truth_response_norm_ratio",
        ),
    )
    magnetic_by_case = {row["case"]: row for row in magnetic}

    absolute_errors = []
    labels = {"left": "Left -2.5 cm", "anchor": "Equal spacing", "right": "Right +2.5 cm"}
    for case in ("left", "anchor", "right"):
        absolute_errors.extend(
            [
                {
                    "structure": labels[case],
                    "model": "Dimension-UNO",
                    "relative_l2_pct": float(v14[case]["dimension_absolute_profile_error_pct"]),
                },
                {
                    "structure": labels[case],
                    "model": "SDF-UNO v14",
                    "relative_l2_pct": float(v14[case]["sdf_absolute_profile_error_pct"]),
                },
            ]
        )

    screening_chart = [
        {
            "information": str(row["model"]).replace("Condition + true ", "True ").replace("Condition + ", ""),
            "test_mean_error_pct": float(row["test_mean_profile_rel_l2_pct"]),
            "test_p90_error_pct": float(row["test_p90_profile_rel_l2_pct"]),
            "rank": int(float(row["test_rank"])),
            "interpretation": "diagnostic upper bound; true intermediate used" if "true" in str(row["model"]).lower() else "direct input screening",
        }
        for row in sorted(screening, key=lambda item: int(float(item["test_rank"])), reverse=True)
    ]

    response_diagnostics = [
        {
            "quantity": "Bohm profile v14",
            "case": "Left -2.5 cm",
            "response_norm_ratio": 0.38621013778678087,
            "response_cosine": -0.1552022165191201,
            "response_error_pct": float(
                json.loads((SNAPSHOT / "v14_retraining_summary.json").read_text(encoding="utf-8"))["change_profile_errors"][0]["retrained_sdf_change_error_pct"]
            ),
        },
        {
            "quantity": "Bohm profile v14",
            "case": "Right +2.5 cm",
            "response_norm_ratio": 0.3355896371615593,
            "response_cosine": 0.9267433953172454,
            "response_error_pct": float(
                json.loads((SNAPSHOT / "v14_retraining_summary.json").read_text(encoding="utf-8"))["change_profile_errors"][1]["retrained_sdf_change_error_pct"]
            ),
        },
        {
            "quantity": "Magnetic |B| v21",
            "case": "Left -2.5 cm",
            "response_norm_ratio": float(magnetic_by_case["left_shift"]["sdf_to_truth_response_norm_ratio"]),
            "response_cosine": float(magnetic_by_case["left_shift"]["sdf_delta_cosine"]),
            "response_error_pct": float(magnetic_by_case["left_shift"]["sdf_delta_error_relative_truth_pct"]),
        },
        {
            "quantity": "Magnetic |B| v21",
            "case": "Right +2.5 cm",
            "response_norm_ratio": float(magnetic_by_case["right_shift"]["sdf_to_truth_response_norm_ratio"]),
            "response_cosine": float(magnetic_by_case["right_shift"]["sdf_delta_cosine"]),
            "response_error_pct": float(magnetic_by_case["right_shift"]["sdf_delta_error_relative_truth_pct"]),
        },
    ]

    recommendations = [
        {
            "priority": "P0",
            "route": "Magnetic/EM",
            "measure": "Vacuum-referenced complex Aphi residual operator",
            "implementation": "Derive per-coil unit-current vacuum Aphi/Br/Bz from SDF part masks, predict a complex loaded-field residual, derive B from Aphi, then predict P_abs and plasma fields causally.",
            "why_it_is_fundamental": "The deterministic field changes correctly for an unseen coil displacement; the network learns only plasma loading and process-dependent correction.",
            "main_risk": "Vacuum amplitude is not the loaded ICP field; the residual and complex calibration must be learned accurately.",
        },
        {
            "priority": "P1",
            "route": "Non-magnetic",
            "measure": "Per-coil set-SDF response operator",
            "implementation": "Encode every coil SDF with shared weights, aggregate by permutation-invariant grid cross-attention, and feed a full-resolution response decoder.",
            "why_it_is_fundamental": "It removes union-SDF/source-mean cancellation while retaining a structure-field representation and variable coil count.",
            "main_risk": "The asymmetric response is still not identified by teacher data; architecture alone cannot guarantee the left case.",
        },
        {
            "priority": "P2",
            "route": "Both",
            "measure": "Condition/geometry orthogonal residual learning",
            "implementation": "Use a cross-fitted condition branch and a geometry residual branch with structure-balanced sampling, pairwise secant direction, and log-response-amplitude objectives.",
            "why_it_is_fundamental": "It prevents unique pp/pp0 values from absorbing geometry effects and directly attacks the observed response attenuation.",
            "main_risk": "Only 10.5% of training cases have a same-coil-count partner within a 5% condition gap, so raw pair subtraction is invalid.",
        },
        {
            "priority": "P3",
            "route": "Both",
            "measure": "Native-resolution wafer branch with consistency",
            "implementation": "Decode ni and Te at native wafer resolution, form Gamma_B deterministically, and supervise the unbinned profile plus 20-bin conference profile and area integral.",
            "why_it_is_fundamental": "It prevents the 440x600 field objective and coarse response path from washing out the narrow region that defines the final QoI.",
            "main_risk": "A direct Bohm head can cheat; strict consistency with ni and Te is required.",
        },
        {
            "priority": "P4",
            "route": "Magnetic/EM",
            "measure": "Aphi derivative and Maxwell/PINO constraints",
            "implementation": "Derive Br=-dAphi/dz and Bz=(1/r)d(rAphi)/dr, penalize disagreement with existing Br/Bz, and add a frequency-domain residual only after conductivity/source coefficients are audited.",
            "why_it_is_fundamental": "It preserves phase, sign, and divergence consistency and supplies supervision beyond pointwise teacher fitting.",
            "main_risk": "An incorrect PDE coefficient or boundary contract would add confident bias; do not enable a guessed residual.",
        },
    ]

    excluded = [
        {"method": "More epochs or width only", "reason": "v21 fits validation loss but retains only about 2% of the COMSOL magnetic response amplitude."},
        {"method": "Increase Bohm-loss weight only", "reason": "v14 improved mean absolute error while left structural-change error worsened to 112.65%."},
        {"method": "Train |B| or B^2 again", "reason": "Magnitude discards phase/sign; v21 B^2 still produced 65-68% absolute magnetic error and nearly no structural response."},
        {"method": "Tune against the three COMSOL curves", "reason": "It would convert the locked unknown-structure evaluation into training/model-selection leakage."},
        {"method": "Add shifted cases as teachers", "reason": "Explicitly outside the requested constraint and would weaken the claimed current-dataset comparison."},
    ]

    experiments = [
        {
            "run": "R0",
            "change": "Frozen v14",
            "validation_question": "Reference absolute and structural response",
            "selection": "None",
            "external_comsol": "Already known reference only",
        },
        {
            "run": "R1",
            "change": "Per-coil set-SDF + condition/geometry residual",
            "validation_question": "Can non-magnetic architecture restore geometry sensitivity?",
            "selection": "Held-out structure delta score + full-field guardrail",
            "external_comsol": "Do not inspect",
        },
        {
            "run": "R2",
            "change": "Vacuum-referenced complex Aphi residual + P_abs causal decoder",
            "validation_question": "Does the physically transported structure signal improve Bohm prediction?",
            "selection": "Aphi/P_abs validation + Bohm profile + response amplitude",
            "external_comsol": "Do not inspect",
        },
        {
            "run": "R3",
            "change": "R2 + derivative/PINO consistency",
            "validation_question": "Does physics regularization improve unseen-structure stability?",
            "selection": "Same metrics; PDE residual is a guardrail, not sole selector",
            "external_comsol": "Do not inspect",
        },
        {
            "run": "R4",
            "change": "Winner, three seeds",
            "validation_question": "Is the conclusion seed-stable?",
            "selection": "Predeclared aggregate across seeds",
            "external_comsol": "Reveal once, then regenerate Figure 00",
        },
    ]

    criteria = [
        {"stage": "Validation", "metric": "Held-out Bohm profile relative L2", "pass": "Lower than v14 for median and p90", "purpose": "General accuracy"},
        {"stage": "Validation", "metric": "Structure-response cosine", "pass": ">= 0.90", "purpose": "Correct response direction"},
        {"stage": "Validation", "metric": "Predicted/truth response norm", "pass": "0.75 to 1.25", "purpose": "No attenuation or explosion"},
        {"stage": "Validation", "metric": "ne/ni/Te/phi spatial quality", "pass": "No metric >5% worse than v14", "purpose": "Field guardrail"},
        {"stage": "Locked COMSOL", "metric": "Figure 00 relative L2", "pass": "SDF below Dimension separately for left, equal, and right", "purpose": "Minimum conference superiority"},
        {"stage": "Locked COMSOL", "metric": "Figure 00 physical accuracy", "pass": "Target <=5% for each structure", "purpose": "COMSOL agreement goal"},
        {"stage": "Locked COMSOL", "metric": "Shift-minus-anchor response error", "pass": "<50% on both shifts; <100% is only viability", "purpose": "Real structural response"},
    ]

    sources = [
        _source(
            "v14_eval",
            "Locked v14 Bohm comparison",
            path="source_snapshot/v14_retraining_summary.json",
            description="Three-structure COMSOL/UNO absolute and structural-change metrics.",
        ),
        _source(
            "v21_magnetic",
            "Magnetic v21 external validation",
            path="source_snapshot/v21_evaluation_summary.json",
            description="Physical magnetic-field errors and structural-response amplitude on the same three layouts.",
        ),
        _source(
            "physics_screen",
            "Existing-field informativeness screening",
            path="source_snapshot/physics_intermediate_screening.json",
            description="Train/validation/test ridge screening using the locked 359-case structure split.",
        ),
        _source(
            "dataset_audit",
            "Existing-dataset structure audit",
            path="source_snapshot/v15_feasibility_summary.json",
            description="Counts teacher structures, asymmetric coverage, and near-condition cross-geometry pair availability.",
        ),
        _source(
            "vacuum_feature",
            "Deterministic vacuum-field feature inventory",
            path="source_snapshot/vacuum_field_summary.json",
            description="Existing unit-current axisymmetric Green-function features for all 60 structures.",
        ),
        _source(
            "pino",
            "Physics-Informed Neural Operator",
            href="https://arxiv.org/abs/2111.03794",
            description="Primary paper combining operator learning with PDE constraints.",
        ),
        _source(
            "gino",
            "Geometry-Informed Neural Operator",
            href="https://papers.nips.cc/paper_files/paper/2023/hash/70518ea42831f02afc3a2828993935ad-Abstract-Conference.html",
            description="Primary NeurIPS paper on SDF/geometry-aware neural operators.",
        ),
        _source(
            "maxwellnet",
            "MaxwellNet",
            href="https://pubs.aip.org/aip/app/article/7/1/011301/2835095/MaxwellNet-Physics-driven-deep-neural-network",
            description="Primary paper using Maxwell-equation residuals for electromagnetic field learning.",
        ),
    ]

    charts = [
        {
            "id": "current_absolute_error",
            "title": "Current Figure 00 Bohm-profile error",
            "subtitle": "Relative L2 against COMSOL for the locked three layouts; lower is better.",
            "type": "bar",
            "dataset": "absolute_errors",
            "sourceId": "v14_eval",
            "valueFormat": "number",
            "encodings": {
                "x": {"field": "structure", "type": "nominal", "label": "Coil layout"},
                "y": {"field": "relative_l2_pct", "type": "quantitative", "label": "Relative L2 error (%)"},
                "color": {"field": "model", "type": "nominal", "label": "Model"},
                "tooltip": [{"field": "relative_l2_pct", "type": "quantitative", "label": "Error (%)"}],
            },
            "yAxisTitle": "Relative L2 error (%)",
        },
        {
            "id": "intermediate_screen",
            "title": "Information available for Bohm-profile prediction",
            "subtitle": "Mean structure-holdout test error from transparent ridge screening; true fields are diagnostic upper bounds, not inference results.",
            "type": "bar",
            "dataset": "screening",
            "sourceId": "physics_screen",
            "valueFormat": "number",
            "encodings": {
                "x": {"field": "information", "type": "nominal", "label": "Information supplied"},
                "y": {"field": "test_mean_error_pct", "type": "quantitative", "label": "Mean relative L2 error (%)"},
                "tooltip": [
                    {"field": "test_mean_error_pct", "type": "quantitative", "label": "Mean error (%)"},
                    {"field": "test_p90_error_pct", "type": "quantitative", "label": "P90 error (%)"},
                ],
            },
            "yAxisTitle": "Mean relative L2 error (%)",
        },
    ]

    tables = [
        {
            "id": "response_diag",
            "title": "Observed structural-response bottleneck",
            "subtitle": "Response is changed-layout minus equal-layout; norm ratio 1 and cosine 1 are ideal.",
            "dataset": "response_diagnostics",
            "sourceId": "v21_magnetic",
            "defaultSort": {"field": "quantity", "direction": "asc"},
            "columns": [
                {"field": "quantity", "label": "Model output", "type": "text"},
                {"field": "case", "label": "Layout", "type": "text"},
                {"field": "response_norm_ratio", "label": "Response norm ratio", "format": "number"},
                {"field": "response_cosine", "label": "Response cosine", "format": "number"},
                {"field": "response_error_pct", "label": "Response error (%)", "format": "number"},
            ],
        },
        {
            "id": "recommendations",
            "title": "Prioritized non-naive interventions",
            "subtitle": "All measures use the existing teacher cases; P0 is the recommended primary route.",
            "dataset": "recommendations",
            "sourceId": "physics_screen",
            "defaultSort": {"field": "priority", "direction": "asc"},
            "columns": [
                {"field": "priority", "label": "Priority", "type": "text"},
                {"field": "route", "label": "Route", "type": "text"},
                {"field": "measure", "label": "Intervention", "type": "text"},
                {"field": "implementation", "label": "Concrete implementation", "type": "text"},
                {"field": "why_it_is_fundamental", "label": "Why it addresses the cause", "type": "text"},
                {"field": "main_risk", "label": "Main risk", "type": "text"},
            ],
        },
        {
            "id": "excluded",
            "title": "Excluded naive or invalid approaches",
            "subtitle": "These do not address the measured bottleneck or would compromise the evaluation.",
            "dataset": "excluded",
            "sourceId": "v14_eval",
            "defaultSort": {"field": "method", "direction": "asc"},
            "columns": [
                {"field": "method", "label": "Excluded approach", "type": "text"},
                {"field": "reason", "label": "Reason", "type": "text"},
            ],
        },
        {
            "id": "experiments",
            "title": "Ablation and model-selection sequence",
            "subtitle": "The left/equal/right COMSOL set remains outside selection until the final reveal.",
            "dataset": "experiments",
            "sourceId": "dataset_audit",
            "defaultSort": {"field": "run", "direction": "asc"},
            "columns": [
                {"field": "run", "label": "Run", "type": "text"},
                {"field": "change", "label": "Only change", "type": "text"},
                {"field": "validation_question", "label": "Question answered", "type": "text"},
                {"field": "selection", "label": "Selection metric", "type": "text"},
                {"field": "external_comsol", "label": "External COMSOL handling", "type": "text"},
            ],
        },
        {
            "id": "criteria",
            "title": "Predeclared success criteria",
            "subtitle": "Mean-only wins are rejected; the three Figure 00 layouts must be judged separately.",
            "dataset": "criteria",
            "sourceId": "v14_eval",
            "defaultSort": {"field": "stage", "direction": "asc"},
            "columns": [
                {"field": "stage", "label": "Stage", "type": "text"},
                {"field": "metric", "label": "Metric", "type": "text"},
                {"field": "pass", "label": "Pass criterion", "type": "text"},
                {"field": "purpose", "label": "Why required", "type": "text"},
            ],
        },
    ]

    cards = [
        {
            "id": "m_left",
            "description": "100% equals the unchanged-anchor response baseline.",
            "dataset": "headline",
            "metrics": [{"label": "v14 left change error", "field": "left_change_error", "format": "percent"}],
        },
        {
            "id": "m_magnetic",
            "description": "Mean predicted/COMSOL magnetic response norm for the two shifts.",
            "dataset": "headline",
            "metrics": [{"label": "v21 magnetic response retained", "field": "magnetic_response_ratio", "format": "percent"}],
        },
        {
            "id": "m_pabs",
            "description": "Diagnostic test error when true P_abs is available; not an inference result.",
            "dataset": "headline",
            "metrics": [{"label": "True P_abs screening error", "field": "pabs_screen_error_pct", "format": "number", "unit": "%"}],
        },
        {
            "id": "m_asym",
            "description": "Individual-spacing, height, or size structures in the current teacher set.",
            "dataset": "headline",
            "metrics": [{"label": "Asymmetric teacher structures", "field": "asymmetric_teachers", "format": "number"}],
        },
    ]

    blocks = [
        {"id": "title", "type": "markdown", "body": "# Bohm 1D精度を上げる抜本改良案"},
        {
            "id": "summary",
            "type": "markdown",
            "body": "## 技術要約\n\n**最優先は、SDFから決定論的に計算した単位電流真空場を基準に、複素loaded-`Aphi`の残差、`P_abs`、プラズマ場、Bohmフラックスを順に結ぶ因果型演算子です。** `|B|`や`B^2`を直接もう一度学習する案ではありません。真空場が未知コイル移動への正しい一次応答を担い、学習器は現在の359ケースからプラズマ負荷とプロセス依存補正だけを学びます。\n\n**磁場を使わない最有力案は、各コイルSDFを共有エンコーダで個別処理するset-SDF演算子と、条件枝／構造残差枝の直交分解です。** 現在のunion-SDFと平均sourceは入力を区別できますが、単一コイルの寄与を結合途中で相殺し得ます。\n\n追加COMSOL教師は使いません。ただし、非対称教師が0件なので、純粋なデータ学習だけで左・右COMSOL曲線への一致を保証することもできません。物理的な決定論的基準場を入れる理由はここにあります。",
        },
        {
            "id": "current_finding",
            "type": "markdown",
            "sourceId": "v14_eval",
            "body": "## 現状は平均値では勝っても、3構造すべてでは一致していない\n\nv14 SDF-UNOは右寄りではDimension-UNOより良い一方、左寄りと基準構造では悪化しています。したがって3ケース平均7.58%対8.11%だけでは精度優位性を主張できません。最終判定は各構造を独立に行う必要があります。",
        },
        {"id": "current_chart", "type": "chart", "chartId": "current_absolute_error"},
        {
            "id": "response_finding",
            "type": "markdown",
            "body": "## 問題は入力識別ではなく、構造応答の向きと振幅が出力まで届かないこと\n\nBohm v14は左移動で応答方向が逆、右移動では方向は合うものの振幅はCOMSOLの約1/3です。磁場v21はさらに厳しく、左右とも応答振幅がCOMSOLの約2%しかありません。`B^2`損失の改善は、構造応答の学習にはつながっていません。",
        },
        {"id": "response_table", "type": "table", "tableId": "response_diag"},
        {
            "id": "screen_finding",
            "type": "markdown",
            "sourceId": "physics_screen",
            "body": "## `P_abs`と複素`Aphi`がBohm精度の主要な中間情報\n\n既存359ケースを固定構造ホールドアウトで診断すると、条件のみのBohm誤差9.97%に対し、union-SDFは4.19%、真値`|B|`は3.44%、真値複素`Aphi`は1.91%、真値`P_abs`は0.80%、両方では0.35%でした。これは真値中間場を使った説明力の上限で、完成モデルの精度ではありません。それでも、磁場振幅単独ではなく、位相を保つ`Aphi`とエネルギー結合を表す`P_abs`を学習経路に置く根拠になります。",
        },
        {"id": "screen_chart", "type": "chart", "chartId": "intermediate_screen"},
        {
            "id": "scope",
            "type": "markdown",
            "sourceId": "dataset_audit",
            "body": "## 対象データと判定量\n\n対象はignited 359ケース、60構造、固定splitのtrain 287／validation 36／test 36です。教師構造はすべて等間隔・共通高さ・共通サイズで、個別コイル移動の教師は0件です。Bohm評価はウェハ近傍10層、20等面積半径ビン、`Gamma_B = ni * sqrt(e Te / m_Ar+)`の相対L2です。ppとpp0は全ケースで一意であり、同コイル数かつ条件差5%以内のcross-geometry partnerを持つtrainケースは10.5%に限られます。",
        },
        {
            "id": "magnetic_method",
            "type": "markdown",
            "sourceId": "vacuum_feature",
            "body": "## 最優先：真空場基準の複素EM→吸収電力→プラズマ演算子\n\n1. 各コイルのpart-SDFから占有sourceを作り、既存の軸対称Green関数で単位電流`Aphi_vac, Br_vac, Bz_vac`を決定論的に計算する。寸法スカラーではなくSDF構造から作る。\n2. `Aphi_loaded = c(pp,pp0) Aphi_vac + Delta Aphi`として、実部・虚部と複素スカラー校正を学習する。`|B|`や`B^2`は主目的にしない。\n3. `Br=-dAphi/dz`, `Bz=(1/r)d(rAphi)/dr`を自動導出し、既存Br/Bz教師との微分整合を課す。\n4. loaded-`Aphi`と条件から`P_abs`を予測し、そこから`Te,ni,ne,phi`をデコードする。初期は真値中間場を混ぜ、学習後半で予測中間場へ切り替えて誤差連鎖を訓練する。\n5. ウェハ枝では`ni,Te`からBohmを必ず物理式で作り、未ビン分布・20ビン分布・面積積分を同時に整合させる。\n\nPDE残差は[Physics-Informed Neural Operator](https://arxiv.org/abs/2111.03794)や[MaxwellNet](https://pubs.aip.org/aip/app/article/7/1/011301/2835095/MaxwellNet-Physics-driven-deep-neural-network)の方向性と整合しますが、周波数・導電率・境界条件を監査できるまでは、推測したMaxwell残差を入れません。",
        },
        {
            "id": "nonmag_method",
            "type": "markdown",
            "body": "## 磁場を使わない抜本案：set-SDFと条件／構造応答の分離\n\n各コイルSDFを同じ小型エンコーダに通し、半径位置を含むgrid-queryとのcross-attentionで集約します。コイル順序に依存せず、個数可変のまま個々の位置・大きさ・高さを保持できます。これはSDFと幾何を演算子に結ぶ[Geometry-Informed Neural Operator](https://papers.nips.cc/paper_files/paper/2023/hash/70518ea42831f02afc3a2828993935ad-Abstract-Conference.html)に近い考え方です。\n\n出力は`Y(pp,pp0,SDF)=Y_condition(pp,pp0)+R_geometry(pp,pp0,SDF)`と分解します。condition枝は構造holdoutでcross-fitし、geometry枝には構造balanced sampling、近条件ペアの方向損失、応答normの対数損失を課します。v16の三次多項式baselineと異なり、枝を共同学習し、潜在表現の直交制約とper-coil経路を持たせる点が本質です。",
        },
        {"id": "recommendation_table", "type": "table", "tableId": "recommendations"},
        {
            "id": "excluded_note",
            "type": "markdown",
            "body": "## エポック・重み・モデル幅だけの調整は候補から除外\n\n測定された失敗は構造応答経路の欠落です。容量や損失重みだけを増やすと基準構造へのfitは改善しても、未知個別移動の応答方向を作れません。",
        },
        {"id": "excluded_table", "type": "table", "tableId": "excluded"},
        {
            "id": "experiment_note",
            "type": "markdown",
            "body": "## 実験は磁場経路と非磁場経路を分けて原因を特定する\n\nR1で表現・分離だけを、R2で物理中間経路を、R3でPDE整合の追加効果を測ります。複数変更を一度に入れず、validationだけで選択してから3 seedを実行します。",
        },
        {"id": "experiment_table", "type": "table", "tableId": "experiments"},
        {
            "id": "limitations",
            "type": "markdown",
            "body": "## 限界と頑健性\n\n中間場スクリーニングは真値`Aphi/P_abs`を使うため、0.35%をそのまま達成予測として扱えません。真空場はunloaded解であり、ICPのskin効果と電力校正は残差学習に依存します。また個別移動教師がない以上、最終3ケースで不一致になる可能性は残ります。左・基準・右COMSOLをモデル選択に使わず、最終一回の外部評価として維持することが結論の信頼性に必須です。",
        },
        {
            "id": "criteria_note",
            "type": "markdown",
            "body": "## Figure 00の合格条件を先に固定する\n\n平均誤差だけでなく、左・基準・右それぞれでDimension-UNOを下回ることを最低条件とします。COMSOL一致目標は各ケース5%以下、構造応答誤差50%未満、応答cosine 0.90以上です。",
        },
        {"id": "criteria_table", "type": "table", "tableId": "criteria"},
        {
            "id": "next",
            "type": "markdown",
            "body": "## 推奨する次の実装\n\n**R2の真空場基準・複素`Aphi`残差・`P_abs`因果デコーダを最初に実装します。** 既存のvacuum-field生成コードと359ケースの`Aphi_real/Aphi_imag/P_abs`を再利用でき、新しいCOMSOL教師は不要です。同時にR1を対照実験として用意し、磁場経路そのものの寄与を分離します。validationで合格しない場合は外部3構造を見ずに棄却します。",
        },
        {
            "id": "questions",
            "type": "markdown",
            "body": "## 残る確認事項\n\n- ppとpp0から真空場の複素振幅を校正する最小の物理パラメータ化は何か。\n- COMSOLモデルから周波数、境界条件、実効導電率を一貫して取り出し、Maxwell残差を定義できるか。\n- `P_abs`の小さな負値を数値誤差として扱うか、符号付きasinh targetで保持するか。\n- per-coil SDFから計算した真空場が、既存CSV寸法からの真空場と許容誤差内で一致するか。",
        },
    ]

    headline_pabs = next(row for row in screening if row["model"] == "Condition + true P_abs")
    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": "Bohm 1D精度を上げる抜本改良案",
            "description": "追加COMSOL教師なしで、磁場経路と非磁場経路を分けて推論精度を改善する技術計画。",
            "generatedAt": "2026-08-25T16:00:00+09:00",
            "charts": charts,
            "tables": tables,
            "sources": sources,
            "blocks": blocks,
        },
        "snapshot": {
            "version": 1,
            "generatedAt": "2026-08-25T16:00:00+09:00",
            "status": "ready",
            "datasets": {
                "headline": [
                    {
                        "left_change_error": 1.1265165819385929,
                        "magnetic_response_ratio": 0.5
                        * (
                            float(magnetic_by_case["left_shift"]["sdf_to_truth_response_norm_ratio"])
                            + float(magnetic_by_case["right_shift"]["sdf_to_truth_response_norm_ratio"])
                        ),
                        "pabs_screen_error_pct": float(headline_pabs["test_mean_profile_rel_l2_pct"]),
                        "asymmetric_teachers": 0,
                    }
                ],
                "absolute_errors": absolute_errors,
                "screening": screening_chart,
                "response_diagnostics": response_diagnostics,
                "recommendations": recommendations,
                "excluded": excluded,
                "experiments": experiments,
                "criteria": criteria,
            },
            "accessIssues": [],
        },
        "sources": sources,
        "package_info": {"originUrl": "artifact://uno-bohm-accuracy-improvement-v24"},
    }
    (OUT / "artifact.json").write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    source_notes = """# Source and report notes

Audience: technical. Delivery mode: portable HTML.

## Required structure mapping

- Title: title block
- Technical summary: summary block
- Key findings with visual evidence: current and screening charts
- Scope/data/metric definitions: scope block
- Model specification/methodology: magnetic and non-magnetic method blocks
- Limitations/robustness: limitations block
- Recommended next steps: next block
- Further questions: questions block

## Chart map

1. Current Figure 00 error: grouped categorical bar; shows that current SDF
   does not win on every structure. Two-root palette through model grouping.
2. Intermediate screening: horizontal single-series bar; ranks diagnostic test
   errors and makes the upper-bound caveat explicit.

## Important analytical limits

- True Aphi/P_abs screening is an informativeness upper bound, not inference.
- The left/equal/right COMSOL cases remain excluded from future selection.
- No claim is made beyond the two shifted external structures.
"""
    (OUT / "SOURCE_NOTES.md").write_text(source_notes, encoding="utf-8")
    print(OUT / "artifact.json")


if __name__ == "__main__":
    main()
