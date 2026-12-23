# Validation report: height-response electromagnetic bottleneck review

## Overall assessment: share with caveats

The diagnosis is reproducible and supports changing the causal factorization of
the model. It does not prove that the proposed v39 architecture will reach the
external accuracy threshold because the existing 359 labelled cases contain no
independent within-structure coil-height teacher mode.

## Calculation spot checks

- The frozen-v29 full-input height-response gains were independently compared
  with the saved v37 evaluation rows. Maximum absolute discrepancy: 0.0.
- All 56 stage-response values and 8 input-intervention rows are finite.
- The intervention contains all 3 fixed seeds (411, 823, 1237), 2 height
  cases, and 4 input modes.
- The existing v29/v36/v37/v38 response-gain rows use the same anchor, mild,
  and strong COMSOL cases and the same response-gain definition.
- The report artifact passed the Data Analytics artifact validator with 5
  bounded datasets, 2 native charts, 3 native tables, and 8 canonical sources.

## Verified findings

1. For the strong height gradient, frozen-v29 response gain is 0.394 with
   SDF and analytical vacuum field together, 0.471 with the analytical
   vacuum field changed alone, and 0.107 with SDF changed alone.
2. The SDF-only strong-height response has direction cosine -0.674 against
   COMSOL, so the learned SDF branch partly opposes the useful field path.
3. Increasing geometry-encoder sophistication from v29 through v38 raises the
   strong-height response gain only from 0.394 to 0.428.
4. Earlier direct magnetic-energy learning v21 and causal-EM v1 do not support
   simply adding a magnetic target; their saved evaluations failed structural
   response or density-tail accuracy.

## Required caveats

- Input intervention is diagnostic, not a causal experiment on the physical
  COMSOL system. It isolates paths inside the frozen neural model.
- Stage-relative changes are expressed in each stage's own normalized space and
  should not be compared as physical units.
- The external height cases have been inspected during prior development and
  are development validation, not a pristine final test.
- The proposed architecture reduces unsupported degrees of freedom but cannot
  create missing teacher information. Final accuracy remains an empirical
  question.

## Reproducibility

- Diagnostic code:
  experiments/conference/analysis/analyze_icp_height_em_bottleneck_v39.py
- Diagnostic output:
  reports/icp_conference_materials/uno_height_em_bottleneck_review_v39/diagnostics.json
- Report payload:
  reports/icp_conference_materials/uno_height_em_bottleneck_review_v39/artifact.json
