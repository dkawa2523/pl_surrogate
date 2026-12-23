# Validation report: shared-single-coil low-rank SDF v38

## Overall assessment: needs revision for the height-response claim

The isolated v38 experiment is reproducible and preserves ordinary held-out
accuracy, but the intended improvement in unseen independent coil-height
response is too small to support the conference claim.

## Implemented model

- Frozen three-seed interaction SDF v37 ensemble as the absolute Bohm-profile baseline.
- Train-only per-coil analytic-field PCA: 96 components, 99.30% variance.
- Train-only per-coil SDF PCA: 24 components, 88.66% variance.
- One shared 5,029-parameter coil encoder with permutation-invariant sum/max aggregation.
- Five POD coefficients for the structure-mean `log(COMSOL / frozen-v37)` correction; 94.02% train variance retained.
- Three independent seeds selected by the fixed six-structure validation split.

No new COMSOL teacher case was added. The external height-gradient profiles
were not used for gradient updates, early stopping, checkpoint/seed selection,
or calibration.

## External result

| Case | Metric | Interaction SDF v37 | Shared-coil SDF v38 |
|---|---|---:|---:|
| Equal height | profile L2 error | **1.077%** | 1.186% |
| Mild gradient | profile L2 error | **1.790%** | 1.874% |
| Strong gradient | profile L2 error | 3.388% | **3.320%** |
| Mild gradient | response gain | 0.417 | **0.430** |
| Strong gradient | response gain | 0.405 | **0.428** |
| Mild gradient | direction cosine | **0.991** | 0.989 |
| Strong gradient | direction cosine | 0.992 | **0.992** |

The response magnitude improves only by 0.013 for the mild case and 0.023 for
the strong case. Both remain far from the ideal value of 1.0. The small strong
case improvement is accompanied by worse equal-height and mild absolute error.

## Internal result

Across three seeds, mean case-level relative-L2 is 1.42–1.49% on validation and
1.16–1.21% on test. Thus the frozen-baseline correction preserves ordinary
accuracy. However, internal pair-response gain is strongly shrunk: the median
is approximately 0.20 on validation and 0.38 on test. This agrees with the
external finding that the model learns corrections conservatively rather than
recovering the missing structural amplitude.

## Alternative simple mappings checked

Fixed moment ridge and shared-coil RBF kernel mean embeddings were selected by
internal validation and evaluated as non-final probes. Their strong-height
response gains were approximately 0.434 and 0.410, respectively, so neither
outperformed the selected five-mode small network in a decision-relevant way.

## Calculation and artifact checks

- All saved COMSOL, v37, v38, and per-seed arrays are finite.
- `comparison_arrays.npz` contains 3 seeds × 3 cases × 20 radial bins.
- Profile L2, response gain, and direction cosine were independently recomputed.
- Maximum discrepancy against the saved CSV values was `4.44e-16`.
- All three checkpoints record five output modes and external-height exclusion flags set to `false` for training and selection usage.
- PNG/SVG figure pairs were rendered and visually inspected.

## Interpretation

The experiment corrects the absolute-model failure of the first direct v38
prototype, but it also shows that high single-coil input-space coverage does
not identify the plasma-response amplitude. Layout-level labels constrain only
the sum of the coil contributions; many single-coil response decompositions fit
the 48 training structures. The shared-coil factorization is therefore useful
as a representation and uncertainty/coverage diagnostic, but not sufficient as
a quantitative teacher-free remedy for the missing differential-height mode.
