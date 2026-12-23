# Source notes

## Report contract

- Audience: technical.
- Decision: whether and how to retrain SDF-UNO without adding asymmetric COMSOL teacher cases.
- Baseline: v14 SDF-UNO versus Dimension-UNO on the locked left/equal/right case.
- Required technical-report roles: technical summary; key findings; scope and definitions; methodology; limitations and robustness; recommended next steps; further questions.

## Chart map

| Section | Question | Family | Fields | Supported claim | Palette policy |
|---|---|---|---|---|---|
| v14 accuracy | Does SDF win for every structure? | Grouped bar | structure, model, relative L2 error | It wins right but loses left | hard two-root cap |
| Pair feasibility | Can raw same-condition structural pairs be formed? | Grouped bar | condition gap, pair scope, case coverage | Same-count near pairs are sparse | hard two-root cap |

## Method notes

- Condition gap is the maximum symmetric multiplicative difference across `pp` and `pp0`.
- Geometry-family checks use the per-coil raster masks. A one-cell rasterization tolerance is allowed when checking common coil size.
- The left-right odd component is `(right-left)/2`; its norm ratio diagnoses structural response attenuation.
- No notebook was created because the isolated analysis script is deterministic, has no interactive exploration state, and writes all reviewed rows used by the report.

## Omitted evidence

- No uncertainty interval is reported for v14 because the locked left/equal/right rerun is a single selected seed.
- No broad unseen-structure coverage claim is made because the external comparison contains only two asymmetric perturbations.
