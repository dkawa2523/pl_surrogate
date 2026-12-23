# Source notes

## Reporting job

- Question: consolidate the most general and technically defensible model configuration from v25-v41, then summarize ICP training points.
- Audience: technical; plasma physics, numerical simulation, semiconductor process, and machine-learning readers.
- Delivery: one MCP report artifact. No model, training code, or production source was changed.

## Evidence inventory

- `uno_sdf_retraining_feasibility_v15/feasibility_summary.json`: dataset size, split, condition uniqueness, and zero individual-geometry teacher structures.
- `uno_local_field_operator_v29/evaluation_summary.json`: importance of per-coil spatial analytic fields for asymmetric radial interventions.
- `uno_shared_coil_lowrank_v38/evaluation_summary.json`: frozen baseline, shared single-coil encoder, low-rank output correction, three-seed metrics.
- `uno_exact_source_em_bottleneck_v39/evaluation_summary.json`: exact-source bottleneck A/B negative result.
- `uno_geometry_path_response_v40/evaluation_summary.json`: geometry-path negative result.
- `uno_local_frame_green_v40/evaluation_summary.json`: absolute L2 improvement without response-gain improvement.
- `uno_v38_radical_design_v41/diagnostics.json`: structure-mode rank, input coverage, output-basis projection, identifiability diagnosis.
- `uno_conditional_volterra_jacobian_v41/evaluation_summary.json` and `k1_ablation/evaluation_summary.json`: CVJ/K1 plateau, condition cross-fit, uncertainty.
- `EXPERIMENT_RETROSPECTIVE.md`: v14-v41の狙い、正負の結果、判断理由、再開条件を文章で保存。
- `experiment_registry.csv`: 主要20検証の機械可読な判断台帳。

## Chart map

1. Height response gain: grouped bar, Mild/Strong x model; proves later complex models do not beat v38 response amplitude.
2. Profile relative L2: grouped bar, Anchor/Mild/Strong x model; proves absolute fit and structural-response accuracy can rank models differently.

## Claim discipline

- `Representation scope`, `supervised geometry-mode scope`, and `validated response scope` are separate.
- The repeated external height cases are development stress tests, not a pristine final test set.
- v29 radial-shift metrics and v38-v41 height-gradient metrics are not ranked on one common scale because the interventions differ.
- No causal claim is made. The missing differential Jacobian is an inference supported by zero teacher rank, high output-basis projection, and repeated architecture plateaus.

## Required-structure mapping

- Technical summary: `summary`.
- Key findings with visual evidence: `model_result_intro`, `height_response_gain`, `l2_intro`, `profile_l2`.
- Scope/data/definitions: `three_ranges_intro`, `support_layers`, `scope`.
- Method/model specification: `recommended_stack`, `candidate_decisions`.
- Experiment history and intent preservation: `retrospective_phases`; full detail is kept in `EXPERIMENT_RETROSPECTIVE.md` and `experiment_registry.csv`.
- Limitations/uncertainty: `limitations`.
- Recommended next steps: `next`.
- Further questions: `questions`.

## Omitted items

- No new COMSOL run, retraining, or hyperparameter search was requested or needed for this synthesis.
- No profile line chart is repeated because the current decision is architectural; the already validated v41 report contains the detailed 1D profiles.
