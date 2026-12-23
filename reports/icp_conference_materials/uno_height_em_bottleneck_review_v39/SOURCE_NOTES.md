# Source notes

- Decision: identify the next generic, non-naive architecture most likely to
  improve unseen coil-height and other structural responses using the existing
  359 labelled cases.
- Audience: technical; model design and validation are the main value.
- Quantitative baseline: fixed anchor/mild/strong COMSOL profiles and frozen
  v29-v38 checkpoints.
- New work in this review: read-only input intervention on the frozen v29
  three-seed ensemble. No training, calibration, checkpoint selection, or
  production-code modification was performed.
- Chart map:
  - gain_plateau: grouped bar; model generation versus response gain, colored
    by mild/strong case.
  - height_intervention: grouped bar; changed input path versus response gain,
    colored by mild/strong case.
- Omitted chart: stage-relative response across vacuum/Aphi/Pabs/profile.
  Those stages have different normalizations and units, so a shared-axis chart
  could imply a physical attenuation ratio that the data do not establish.
- Report structure mapping:
  - technical summary: summary
  - key findings and visual evidence: plateau_text through evidence_table
  - scope and definitions: scope
  - model specification and methodology: architecture, design_table, training
  - limitations and robustness: limitations
  - recommended next steps: gates, validation_gates, next
  - further questions: questions
