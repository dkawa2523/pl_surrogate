"""Build the canonical Data Analytics artifact for the SDF retraining plan."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/icp_conference_materials/uno_sdf_retraining_feasibility_v15"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _source(source_id: str, label: str, path: str, description: str) -> dict[str, Any]:
    return {
        "id": source_id,
        "label": label,
        "path": path,
        "query": {
            "language": "python",
            "description": description,
            "executed_at": "2026-08-24T00:00:00+09:00",
        },
    }


def main() -> None:
    summary = json.loads((OUT / "feasibility_summary.json").read_text(encoding="utf-8"))
    coverage_raw = _read_csv(OUT / "condition_pair_coverage.csv")

    absolute_rows: list[dict[str, Any]] = []
    for row in summary["current_v14"]["absolute_profile_errors"]:
        if row["case"] == "mean":
            continue
        label = {"left": "Left -2.5 cm", "anchor": "Equal", "right": "Right +2.5 cm"}[row["case"]]
        absolute_rows.extend(
            [
                {"structure": label, "model": "SDF-UNO (v14)", "relative_l2_pct": float(row["retrained_sdf_pct"])},
                {"structure": label, "model": "Dimension-UNO", "relative_l2_pct": float(row["dimension_pct"])},
            ]
        )

    coverage_rows = [
        {
            "condition_gap": f"≤{float(row['max_condition_gap_pct']):g}%",
            "pair_scope": "Same coil count" if row["pair_scope"] == "same_coil_count" else "Any coil count",
            "case_coverage_pct": float(row["train_case_coverage_pct"]),
            "pair_count": int(row["unordered_pair_count"]),
        }
        for row in coverage_raw
    ]

    response_rows = [
        {
            "component": "Left-right directional response" if row["component"] == "odd_left_right" else "Symmetric curvature response",
            "predicted_to_truth_norm_ratio": float(row["predicted_to_truth_norm_ratio"]),
            "cosine_similarity": float(row["cosine_similarity"]),
            "relative_error_pct": float(row["relative_error_pct"]),
        }
        for row in summary["current_v14"]["left_right_response_components"]
    ]

    left_change_error = next(
        float(row["retrained_sdf_change_error_pct"])
        for row in summary["current_v14"]["structural_change_errors"]
        if row["case"].startswith("Left")
    )
    odd = next(row for row in response_rows if row["component"].startswith("Left-right"))
    metrics = [
        {
            "training_3coil_structures": int(summary["dataset"]["train_structures_by_coil_count"]["3"]),
            "asymmetric_teacher_structures": 0,
            "odd_response_ratio": odd["predicted_to_truth_norm_ratio"],
            "left_change_error_ratio": left_change_error / 100.0,
        }
    ]

    recommendations = [
        {
            "priority": "P0",
            "measure": "Freeze the evaluation protocol",
            "implementation": "Keep the structure split and all left/equal/right COMSOL cases out of model and checkpoint selection.",
            "why": "Prevents the claimed unknown-structure result from becoming test-set tuning.",
            "expected_effect": "Claim validity, not direct accuracy",
            "effort": "Low",
        },
        {
            "priority": "P1",
            "measure": "Condition-residual structural delta loss",
            "implementation": "Cross-fit a pp/pp0-only branch, learn the remaining SDF response, and penalize delta shape, direction, and log-amplitude between structures.",
            "why": "Directly targets the observed 0.149 response-amplitude ratio while avoiding raw pair differences confounded by unique pp/pp0 values.",
            "expected_effect": "Highest near-term gain",
            "effort": "Medium",
        },
        {
            "priority": "P2",
            "measure": "Use existing EM fields as auxiliary supervision",
            "implementation": "Add Aphi_real, Aphi_imag, and non-negative P_abs heads or a two-stage SDF→EM→plasma model; keep the four plasma fields as final outputs.",
            "why": "Coil displacement first changes electromagnetic coupling and power deposition; those labels already exist for all current cases.",
            "expected_effect": "Improves causal geometry sensitivity",
            "effort": "Medium–high",
        },
        {
            "priority": "P3",
            "measure": "Preserve local coil information through the encoder",
            "implementation": "Use shared per-coil SDF/source tokens with radial position encoding, then cross-attend or FiLM-condition the plasma decoder; optionally add a deterministic Biot–Savart influence field.",
            "why": "Union SDF is distinguishable, but skip-free quarter-grid response decoding can attenuate a single-coil displacement.",
            "expected_effect": "Needed if P1/P2 still under-respond",
            "effort": "High",
        },
        {
            "priority": "P4",
            "measure": "Keep absolute and physics guardrails",
            "implementation": "Retain full-field loss, wafer Bohm loss, density balance, and add P_abs checks; do not simply increase the v14 Bohm weight.",
            "why": "Prevents a stronger delta response from degrading the equal case or global fields.",
            "expected_effect": "Stability and physical plausibility",
            "effort": "Low–medium",
        },
        {
            "priority": "P5",
            "measure": "Multi-seed ablation before the locked COMSOL reveal",
            "implementation": "Screen one seed on validation, then retrain the winner with at least three seeds and reveal external COMSOL once.",
            "why": "A two-case apparent win is not clear evidence unless it is stable across seeds and ablations.",
            "expected_effect": "Evidence strength",
            "effort": "Medium",
        },
    ]

    experiments = [
        {"run": "R0", "change": "Current v14 checkpoint", "purpose": "Frozen reference", "selection_metric": "None"},
        {"run": "R1", "change": "P1 only", "purpose": "Test whether weak response is mainly an objective problem", "selection_metric": "Validation residual-delta score + absolute guardrail"},
        {"run": "R2", "change": "P1 + P2", "purpose": "Inject the SDF→EM→plasma mechanism", "selection_metric": "R1 metrics + EM validation"},
        {"run": "R3", "change": "P1 + P2 + P3", "purpose": "Test the representation/encoder bottleneck", "selection_metric": "Same locked validation composite"},
    ]

    criteria = [
        {"stage": "Validation selection", "metric": "Structural residual delta relative L2", "criterion": "Lower than R0 across held-out structures", "role": "Primary"},
        {"stage": "Validation selection", "metric": "Delta cosine and amplitude ratio", "criterion": "Cosine ≥ 0.8; norm ratio 0.7–1.3", "role": "Primary"},
        {"stage": "Validation guardrail", "metric": "Existing full-field quality score", "criterion": "No more than 5% worse than R0", "role": "Guardrail"},
        {"stage": "Locked external test", "metric": "Absolute Bohm-profile error", "criterion": "SDF below Dimension for left and right separately", "role": "Conference claim"},
        {"stage": "Locked external test", "metric": "Change-profile relative error", "criterion": "Below 50% for both left and right; below 100% is only minimum viability", "role": "Conference claim"},
        {"stage": "Robustness", "metric": "Seed stability", "criterion": "Same conclusion for at least 3 seeds, reported as mean ± spread", "role": "Conference claim"},
    ]

    sources = [
        _source(
            "feasibility_analysis",
            "Current-dataset feasibility audit",
            "experiments/conference/scripts/analyze_icp_sdf_retraining_feasibility_v15.py",
            "Profiles the 359-case index, structure masks, near-condition pair coverage, and v14 response components.",
        ),
        _source(
            "v14_evaluation",
            "Locked left/equal/right COMSOL comparison",
            "reports/icp_conference_materials/uno_structure_target_retrained_v14/retraining_summary.json",
            "Loads the already-computed v14 absolute-profile and structural-change errors.",
        ),
        _source(
            "dataset_index",
            "ICP Stage 4 ignited-case index",
            "data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1/index_ignited.csv",
            "Defines case, structure, split, operating-condition, field-pack, and structure-pack records.",
        ),
        _source(
            "resolved_training",
            "Resolved v14 SDF-UNO training configuration",
            "runs/icp_sdf_bohm_retraining_v14/full/bohm_s4/resolved_config.yaml",
            "Defines the input representation, response adapter, split, and training recipe used by v14.",
        ),
    ]

    manifest_sources = [{"id": item["id"], "label": item["label"], "path": item["path"]} for item in sources]

    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": "SDF-UNO accuracy improvement and retraining plan",
            "description": "A source-backed plan to improve unknown-structure response without adding new COMSOL teacher cases.",
            "generatedAt": "2026-08-24T00:00:00+09:00",
            "cards": [
                {"id": "m_train3", "description": "Locked training split only.", "dataset": "headline_metrics", "sourceId": "feasibility_analysis", "metrics": [{"label": "Training 3-coil structures", "field": "training_3coil_structures", "format": "number"}]},
                {"id": "m_asym", "description": "Individual spacing, height, or size teacher structures.", "dataset": "headline_metrics", "sourceId": "feasibility_analysis", "metrics": [{"label": "Asymmetric teacher structures", "field": "asymmetric_teacher_structures", "format": "number"}]},
                {"id": "m_odd", "description": "Norm of predicted (right-left)/2 divided by COMSOL truth.", "dataset": "headline_metrics", "sourceId": "feasibility_analysis", "metrics": [{"label": "Captured left-right response amplitude", "field": "odd_response_ratio", "format": "percent"}]},
                {"id": "m_left", "description": "Relative error of the left structural change profile; 100% equals no response.", "dataset": "headline_metrics", "sourceId": "v14_evaluation", "metrics": [{"label": "Left change-profile error", "field": "left_change_error_ratio", "format": "percent"}]},
            ],
            "charts": [
                {
                    "id": "absolute_error",
                    "title": "Absolute Bohm-profile error by structure",
                    "subtitle": "Relative L2 error against COMSOL; lower is better.",
                    "type": "bar",
                    "dataset": "absolute_errors",
                    "sourceId": "v14_evaluation",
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
                    "id": "pair_coverage",
                    "title": "Near-condition cross-geometry pair coverage",
                    "subtitle": "Share of 287 training cases with another geometry inside each pp/pp0 gap threshold.",
                    "type": "bar",
                    "dataset": "pair_coverage",
                    "sourceId": "feasibility_analysis",
                    "valueFormat": "number",
                    "encodings": {
                        "x": {"field": "condition_gap", "type": "nominal", "label": "Maximum pp/pp0 gap"},
                        "y": {"field": "case_coverage_pct", "type": "quantitative", "label": "Training-case coverage (%)"},
                        "color": {"field": "pair_scope", "type": "nominal", "label": "Pair scope"},
                        "tooltip": [{"field": "pair_count", "type": "quantitative", "label": "Unordered pairs"}],
                    },
                    "yAxisTitle": "Training-case coverage (%)",
                },
            ],
            "tables": [
                {
                    "id": "response_diag",
                    "title": "Left-right response decomposition",
                    "subtitle": "v14 SDF-UNO versus COMSOL for the locked three-structure case.",
                    "dataset": "response_diagnostic",
                    "sourceId": "feasibility_analysis",
                    "defaultSort": {"field": "relative_error_pct", "direction": "desc"},
                    "columns": [
                        {"field": "component", "label": "Response component", "type": "text"},
                        {"field": "predicted_to_truth_norm_ratio", "label": "Amplitude ratio", "format": "number"},
                        {"field": "cosine_similarity", "label": "Cosine", "format": "number"},
                        {"field": "relative_error_pct", "label": "Relative error (%)", "format": "number"},
                    ],
                },
                {
                    "id": "recommendations",
                    "title": "Prioritized accuracy measures",
                    "subtitle": "Measures use only the existing 359-case teacher set.",
                    "dataset": "recommendations",
                    "sourceId": "feasibility_analysis",
                    "defaultSort": {"field": "priority", "direction": "asc"},
                    "columns": [
                        {"field": "priority", "label": "Priority", "type": "text"},
                        {"field": "measure", "label": "Measure", "type": "text"},
                        {"field": "implementation", "label": "Implementation", "type": "text"},
                        {"field": "why", "label": "Why", "type": "text"},
                        {"field": "expected_effect", "label": "Expected effect", "type": "text"},
                        {"field": "effort", "label": "Effort", "type": "text"},
                    ],
                },
                {
                    "id": "experiments",
                    "title": "Ablation sequence",
                    "subtitle": "Only validation data select the winner; external COMSOL remains locked.",
                    "dataset": "experiments",
                    "sourceId": "feasibility_analysis",
                    "defaultSort": {"field": "run", "direction": "asc"},
                    "columns": [
                        {"field": "run", "label": "Run", "type": "text"},
                        {"field": "change", "label": "Change", "type": "text"},
                        {"field": "purpose", "label": "Diagnostic purpose", "type": "text"},
                        {"field": "selection_metric", "label": "Selection", "type": "text"},
                    ],
                },
                {
                    "id": "criteria",
                    "title": "Go/no-go criteria",
                    "subtitle": "Thresholds separate model selection, guardrails, and the conference claim.",
                    "dataset": "criteria",
                    "sourceId": "feasibility_analysis",
                    "defaultSort": {"field": "stage", "direction": "asc"},
                    "columns": [
                        {"field": "stage", "label": "Stage", "type": "text"},
                        {"field": "metric", "label": "Metric", "type": "text"},
                        {"field": "criterion", "label": "Criterion", "type": "text"},
                        {"field": "role", "label": "Role", "type": "text"},
                    ],
                },
            ],
            "sources": manifest_sources,
            "blocks": [
                {"id": "title", "type": "markdown", "body": "# SDF-UNO accuracy improvement and retraining plan"},
                {"id": "technical_summary", "type": "markdown", "sourceId": "feasibility_analysis", "body": "## Technical summary\n\n**Retraining can improve SDF-UNO, but increasing the absolute Bohm-profile loss again is not the right first move.** v14 reduced the three-case mean absolute error, yet the left structural-change error remained 112.7%, worse than the 100% no-response reference. The model captures the rough left-right direction (cosine 0.732) but only 14.9% of its COMSOL amplitude.\n\n**The primary intervention is a condition-residual structural-delta objective.** It should explicitly learn response direction and amplitude after separating pp/pp0 effects. Existing Aphi and P_abs fields should then supervise the physical SDF→EM→plasma path. A per-coil geometry encoder is the next escalation if the response remains attenuated.\n\n**This plan does not add individual-structure COMSOL teacher cases.** The left/equal/right COMSOL set stays locked for the final test."},
                {"id": "headline", "type": "metric-strip", "cardIds": ["m_train3", "m_asym", "m_odd", "m_left"]},
                {"id": "finding_accuracy", "type": "markdown", "sourceId": "v14_evaluation", "body": "## v14 improved the mean but did not establish structure-by-structure superiority\n\nSDF-UNO is better on the right case and worse on the left case. The mean advantage therefore cannot support the conference statement by itself; success must be defined separately for both directions."},
                {"id": "absolute_chart", "type": "chart", "chartId": "absolute_error"},
                {"id": "finding_response", "type": "markdown", "sourceId": "feasibility_analysis", "body": "## The failure is mainly attenuated structural sensitivity\n\nThe odd component, `(right-left)/2`, isolates directional sensitivity to middle-coil displacement. Its cosine is positive, but the predicted norm is only 0.149 of COMSOL. The model is not completely geometry-blind; it is under-responsive."},
                {"id": "response_table", "type": "table", "tableId": "response_diag"},
                {"id": "scope", "type": "markdown", "sourceId": "dataset_index", "body": "## The teacher set does not contain the target asymmetric deformation\n\nThe dataset has 359 ignited cases and 60 structures, with 48 structures in training. All teacher structures use equal radial spacing, common height, and common size. Only eight three-coil structures are in the training split. Both pp and pp0 are unique for every case, so there is no exact same-condition cross-geometry pair."},
                {"id": "pair_note", "type": "markdown", "sourceId": "feasibility_analysis", "body": "## Raw pairwise loss would be confounded by operating-condition differences\n\nAt a 5% maximum pp/pp0 gap, only 10.5% of training cases have a same-coil-count partner. Pairwise structure learning is still useful, but targets must first be residualized against the process-condition response instead of subtracting raw fields."},
                {"id": "pair_chart", "type": "chart", "chartId": "pair_coverage"},
                {"id": "method", "type": "markdown", "sourceId": "resolved_training", "body": "## Recommended model objective and architecture\n\nUse an additive model `prediction = process branch(pp, pp0) + structure branch(SDF, pp, pp0)`. Cross-fit the process branch by held-out structure, then train the structure branch on residual fields. For residual pairs, combine a delta-shape loss, cosine-direction loss, and log-amplitude loss. Keep the full-field and absolute wafer losses as guardrails.\n\nAdd auxiliary Aphi-real, Aphi-imaginary, and P_abs supervision from the existing field packs. If the response norm remains low, replace the union-only coarse path with shared per-coil SDF/source tokens and radial positional encoding, connected to the plasma decoder by nonlocal attention or conditioning."},
                {"id": "recommendation_table", "type": "table", "tableId": "recommendations"},
                {"id": "experiment_design", "type": "markdown", "body": "## Ablation is required to identify what actually fixes the left case\n\nRun the objective change before the larger architecture change. This preserves a causal interpretation of the improvement and avoids selecting a complex model merely because it has more capacity."},
                {"id": "experiment_table", "type": "table", "tableId": "experiments"},
                {"id": "limitations", "type": "markdown", "sourceId": "feasibility_analysis", "body": "## Limitations and robustness\n\nNo training objective can manufacture the missing asymmetric teacher distribution. P1–P3 improve inductive bias and use existing physics labels, but they do not guarantee the left/right result. The external COMSOL cases must not be used for hyperparameter or checkpoint selection. Two perturbations can establish performance only for those perturbations, not a broad unknown-structure domain."},
                {"id": "criteria_note", "type": "markdown", "body": "## The conference claim needs bilateral and seed-stable success\n\nA mean error win is insufficient. The model should beat Dimension-UNO on left and right separately, reproduce the structural change rather than merely the absolute profile, and retain the same conclusion across seeds."},
                {"id": "criteria_table", "type": "table", "tableId": "criteria"},
                {"id": "next_steps", "type": "markdown", "body": "## Recommended next step\n\nImplement R1 first as a bounded modification to the existing training path. If validation shows a materially larger delta-response amplitude without degrading absolute accuracy, proceed to R2. Escalate to R3 only if the amplitude remains strongly attenuated. After selecting the winner on validation and completing three seeds, run the locked left/equal/right COMSOL comparison once and regenerate the conference figure."},
                {"id": "further_questions", "type": "markdown", "body": "## Further questions\n\n- How much of the geometry residual is already explained by P_abs versus Aphi?\n- Does the response attenuation occur in the encoder latent, the response adapter, or the Bohm post-processing?\n- Can a deterministic coil-influence field replace the higher-cost per-coil attention branch?"},
            ],
        },
        "snapshot": {
            "version": 1,
            "generatedAt": "2026-08-24T00:00:00+09:00",
            "status": "ready",
            "datasets": {
                "headline_metrics": metrics,
                "absolute_errors": absolute_rows,
                "pair_coverage": coverage_rows,
                "response_diagnostic": response_rows,
                "recommendations": recommendations,
                "experiments": experiments,
                "criteria": criteria,
            },
            "accessIssues": [],
        },
        "sources": sources,
        "package_info": {"originUrl": "artifact://uno-sdf-retraining-feasibility-v15"},
    }

    (OUT / "artifact.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT / "artifact.json")


if __name__ == "__main__":
    main()
