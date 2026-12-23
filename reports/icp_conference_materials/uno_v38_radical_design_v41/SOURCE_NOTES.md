# Source notes

- Decision: choose the only non-naive, general post-v38 experiment that can plausibly improve symmetry-breaking coil interventions without new COMSOL labels or PDE residual constraints.
- Audience: technical; the main value is dataset identifiability, model factorization, and falsifiable evaluation.
- Controlling evidence:
  - `diagnostics.json`: exact 60-layout inventory, geometry-mode rank, input-field coverage, output-response coverage.
  - `../uno_shared_coil_lowrank_v38/evaluation_summary.json`: v38 absolute and response baseline.
  - `../uno_geometry_path_response_v40/evaluation_summary.json`: failed feature-space path pilot.
  - `../uno_local_frame_green_v40/evaluation_summary.json`: partially successful wafer-local Green pilot.
- Chart map:
  - `bottleneck_chain`: grouped bars for five independently defined 0–1 diagnostics, separated by mild/strong case. These are not multiplied into a serial transfer efficiency.
- Omitted visual: a 2-D embedding of geometry. The exact rank result is stronger and easier to audit: all 60 labelled layouts have zero within-structure z/size variation.
- Required structure mapping:
  - technical summary: `summary`
  - key findings and visual evidence: `evidence_intro`, `bottleneck_chart`, `geometry_intro`, `geometry_table`
  - scope and definitions: `definitions`
  - methodology/model specification: `model_spec`, `candidate_intro`, `candidate_table`
  - limitations and robustness: `limitations`
  - recommended next steps: `experiment_intro`, `gate_table`, `recommendation`
  - further questions: `questions`

