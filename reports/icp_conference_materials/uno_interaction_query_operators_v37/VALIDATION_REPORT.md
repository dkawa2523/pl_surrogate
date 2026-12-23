# Validation report: interaction-aware and wafer-query SDF operators v37

## Overall assessment: needs revision for the height-accuracy claim

The two requested generic architectures were implemented and trained with the
existing 359 labelled cases and the existing structure-group split.  No new
COMSOL teacher case, response calibration, or height-case checkpoint selection
was used.  Both architectures learn ordinary held-out cases, but neither
recovers the missing magnitude of the unseen independent coil-height response.

## Implemented architectures

1. **Interaction Set v37-I**: shared per-coil SDF/vacuum-field encoding,
   first-order sum/max terms, explicit pairwise coil terms, condition-aware
   gating, and fusion before the Aphi/Pabs/plasma field pipeline.
2. **Wafer-query v37-Q**: continuous radial queries that attend to every coil
   through query-relative radius/height, per-coil SDF tokens, and analytic
   Aphi/Br/Bz samples, with a zero-initialized correction to the v29 profile
   path.

Both are permutation-invariant set models and are initialized from the same
v29 checkpoints.  Reordering the three active coils changed the normalized
profile by relative L2 values of `7.5e-5` (v37-I) and `1.1e-4` (v37-Q), which is
consistent with floating-point reduction-order noise.

## External height-gradient result

Three-seed ensemble results:

| Case | Metric | SDF v29 | SDF v36 | v37-I | v37-Q |
|---|---|---:|---:|---:|---:|
| Equal height | profile L2 error | 1.226% | 1.129% | **1.077%** | **0.897%** |
| Mild gradient | profile L2 error | 1.758% | **1.741%** | 1.790% | 1.758% |
| Strong gradient | profile L2 error | **3.353%** | 3.365% | 3.388% | 3.497% |
| Mild gradient | response gain | 0.416 | 0.417 | **0.417** | 0.384 |
| Strong gradient | response gain | 0.394 | 0.396 | **0.405** | 0.374 |
| Mild gradient | direction cosine | 0.989 | 0.989 | 0.991 | **0.992** |
| Strong gradient | direction cosine | 0.991 | 0.990 | 0.992 | **0.993** |

The field-stage interaction term provides only a small strong-gradient gain
increase from 0.396 to 0.405.  The wafer-query model improves the equal-height
anchor but reduces height-response magnitude.  Both retain the correct response
direction while predicting only about 37-41% of the COMSOL change.

## Internal holdout result

Mean test relative-L2 across three seeds is approximately 1.338% for v37-I and
1.181% for v37-Q, compared with 1.343% for v36.  The query model therefore
improves ordinary structure-group generalization, but that improvement does not
transfer to the unseen within-structure differential-height mode.

Strong-gradient response gain by seed is:

| Seed | v37-I | v37-Q |
|---:|---:|---:|
| 411 | 0.516 | 0.459 |
| 823 | 0.317 | 0.296 |
| 1237 | 0.398 | 0.381 |

This seed spread is material.  No seed produces a response close to the ideal
gain of 1.0.

## Calculation and artifact checks

- Every profile error, response gain, and direction cosine was independently
  recomputed from `comparison_arrays.npz`; maximum discrepancy with the saved
  CSV values was exactly zero at stored precision.
- All arrays are finite and both variants contain three independent seed
  predictions for all three cases and 20 radial bins.
- Three PNG/SVG figure pairs were generated and visually inspected.
- The two checkpoints record that external height cases were not used for
  gradient updates, checkpoint/seed selection, calibration, or post-processing.
- The external height cases were already inspected in earlier v35/v36
  architecture iterations, so this is development validation rather than a
  pristine final test.

## Interpretation

The negative result is technically informative: adding the correct set
symmetry, pair interactions, and explicit relative-coordinate queries improves
the representation and ordinary holdout accuracy, but it does not identify the
amplitude of a structural mode absent from the labelled teacher set.  The next
experiment should therefore test field-difference subspace coverage and learn
the Bohm response in that electromagnetic tangent space, rather than add another
geometry encoder or final-output residual head.
