# Source notes

## Reporting job

- Question: define a non-naive formal SDF/Dimension training and optimization protocol using legacy359 + v43 data, and independently re-evaluate prior ICP versions.
- Audience: technical; plasma physics, numerical simulation, semiconductor process, and machine-learning readers.
- Delivery: portable HTML technical report plus reproducible Markdown and CSV evidence.

## Evidence inventory

- `data/designs/icp_v43_structure_600/design_manifest.csv`: exact Dimension-manifold representability and G1–G4 layout roles.
- `data/outputs_icp_stage4_plus_v43_csv_npz_causal_em_pabs_v1/combined_dataset_summary.json`: combined 957-case split.
- `data/outputs_icp_stage4_plus_v43_csv_npz_causal_em_pabs_v1/feature_contract.json`: common and v43-only channels.
- `runs/icp_stage4_reeval_v43/v43_compact_quality_recheck.json`: fresh 598-case integrity recheck.
- `runs/icp_stage4_reeval_v43/legacy_common_height_v1/reevaluation_manifest.json`: checkpoint/script hashes and device.
- `runs/icp_stage4_reeval_v43/legacy_common_height_v1/common_external_metrics.csv`: independent common-formula metric recomputation.
- `runs/icp_stage4_reeval_v43/legacy_common_height_v1/reproducibility_checks.csv`: isolated versus prior saved arrays.
- `runs/icp_stage4_reeval_v43/legacy_common_height_v1/processing_effect_registry.csv`: version intent, effect, and adoption decision.

## Chart map

1. Exact geometry encoding coverage: categorical bar; x representation, y exact coverage; supports the claim that SDF describes all 120 v43 layouts while the current Dimension manifold exactly describes 22.
2. Mean structural response gain: horizontal bar; y frozen version, x Mild/Strong mean gain; supports v38 as the largest late-series response baseline.
3. Mean profile relative L2: horizontal bar; y frozen version, x mean relative L2; shows that absolute fit and structural-response amplitude rank models differently.

Palette policy: single-root preferred, no semantic reliance on color. All charts use zero-based absolute magnitude axes.

## Claim discipline

- Exact input coverage, supervised mode coverage, validated prediction range, and optimization utility are separate claims.
- The old height cases are a previously observed development stress test, not a pristine final test.
- The Dimension historical result refers to the current restricted global manifold, not every possible explicit per-coil dimension encoding.
- A formal explicit-dimension set control is required before claiming that SDF itself, rather than additional geometry variables, improves prediction.
- Final optimization claims require COMSOL regret, not surrogate objective values alone.

## Required structure mapping

- Technical summary: `technical_summary`.
- Key findings with visual evidence: `coverage_intro`, `past_intro`, `l2_intro` plus three charts.
- Scope/data/definitions: `scope`, `splits`.
- Model specification/methodology: `models_intro`, `models`, `method`.
- Limitations/robustness: `limitations`, pre-registered `gates`.
- Recommended next steps: `optimization`, `next`.
- Further questions: `questions`.

## QA notes

- The fresh compact validation reports 598/598 accepted, failure 0, split leakage 0. Its single warning (`design_metadata rows=600 index rows=598`) is expected because two v43 off-state candidates are intentionally excluded from the ignited index.
- Six isolated version reports (covering seven v38–v41 model variants) reproduce prior comparison arrays with maximum absolute numeric difference 0.

