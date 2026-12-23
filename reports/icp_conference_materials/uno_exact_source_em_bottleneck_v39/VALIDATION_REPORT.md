# v39A/B validation report

## Overall assessment

**Implementation and evaluation: ready to share.  Intended SDF-superiority claim: needs revision.**

The isolated experiment is reproducible and its saved metrics agree exactly
with an independent recomputation from `comparison_arrays.npz`.  However,
neither v39A nor v39B improves the amplitude of the unseen per-coil height
response relative to the latest v38 model.

## Methodology

- Labelled data: the existing 359 COMSOL cases and the existing
  structure-group train/validation/test split.
- New COMSOL teacher cases: 0.
- Checkpoint selection: internal validation only.  Every checkpoint records
  `selection_uses_external_height_cases = false`.
- Final external cases: equal height, mild offsets (-0.25/0/+0.25 cm), and
  strong offsets (-0.50/0/+0.50 cm).
- Ensemble: seeds 411, 823, and 1237.
- v39A: analytic complex-Aphi source plus source-orthogonal residual; v29
  downstream pathways retained.
- v39B: the same EM stage; raw SDF and vacuum fields cannot bypass predicted
  Aphi downstream.

## Calculation spot-checks

- External relative-L2 values: recomputed from the saved 20-bin profiles;
  maximum discrepancy from the CSV is 0.0 percentage points.
- Finite values: all saved COMSOL, Dimension, v29, v38, v39A, and v39B arrays
  are finite.
- Internal test mean Bohm relative-L2: v39A 1.075%; v39B 1.589%.
- Internal test complex-Aphi pair response: v39A gain 1.003 and direction
  cosine 0.994; v39B gain 1.004 and direction cosine 0.992.
- External response gain, mild/strong: v38 0.430/0.428; v39A 0.408/0.395;
  v39B 0.347/0.336.
- External response direction cosine remains high: v39A 0.992/0.993 and
  v39B 0.996/0.996.

## Interpretation

The new factorization successfully preserves response magnitude for structural
differences represented by the labelled structure-group pairs.  It does not
identify the missing within-structure differential-height mode.  The external
profiles change in the correct radial direction, but only by roughly 34-41% of
the COMSOL amplitude.  The strict v39B bottleneck improves the equal-height
anchor error while attenuating the unseen height response even more.

This rules out the simpler hypothesis that the failure was caused only by a
raw-SDF/vacuum shortcut around the magnetic stage.  The remaining limitation is
the mismatch between the supported labelled structural modes and the external
per-coil height mode.

## Chart map

| Figure | Question | Form | Supported takeaway |
|---|---|---|---|
| `00_bohm_flux_exact_source_v39ab_comparison` | Do the full predicted profiles follow COMSOL for each height case? | Three aligned profile panels with coil layouts | A/B fit the anchor but under-react for mild and strong height offsets. |
| `01_external_metrics_exact_source_v39ab` | Is error lower and is response magnitude/direction correct? | Grouped bars plus direction dots | v38 retains the largest response gain; all SDF variants preserve direction. |
| `02_internal_metrics_exact_source_v39ab` | Did training learn labelled holdout differences? | Seed bars and response-gain dot plots | Internal pair response is near unity, revealing an external-mode generalization gap. |

## Required caveat

The three external height cases are a focused stress test, not a random sample
of all possible unseen geometries.  These results support a conclusion about
this differential-height mode; they do not by themselves measure global SDF
coverage over the entire geometry space.
