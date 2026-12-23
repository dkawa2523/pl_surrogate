# Condition-residual SDF-UNO retraining result

## Decision

Do not adopt this checkpoint as the conference SDF-UNO result.  The method
improved the left-layout absolute Bohm-profile error, but did not establish a
consistent advantage over Dimension-UNO across left, equal, and right layouts.

## Training contract

- Source cases: the existing 359-case dataset only.
- New COMSOL teacher cases: 0.
- Frozen split: train 287, validation 36, test 36; IDs exactly match the prior run.
- Condition baseline: cubic ridge model of `log(pp)` and `log(pp0)`, fitted on
  training cases only.
- SDF target: physical field minus the condition baseline.
- Model selection: best validation residual loss.
- Effective training: one warm-start epoch followed by a two-epoch continuation;
  the continuation selected its first epoch.

The validation residual loss decreased from 1.9163 to 1.4635 (23.6%).

## Three-geometry comparison

The COMSOL fields were never used as training targets or by checkpoint
selection code.  However, an initial one-epoch model was inspected on these
three cases before the validation-driven continuation, so this final comparison
must not be described as a statistically untouched holdout.

Absolute Bohm-profile relative-L2 error:

| Layout | Dimension-UNO | Previous SDF-UNO v14 | Residual SDF-UNO v16 |
|---|---:|---:|---:|
| Middle coil -2.5 cm | 8.93% | 12.06% | **8.23%** |
| Equal spacing | **1.44%** | 2.74% | 5.78% |
| Middle coil +2.5 cm | **13.97%** | 7.95% | 14.11% |
| Three-layout mean | 8.11% | **7.58%** | 9.38% |

Structural-change error relative to COMSOL change (no-response reference = 100%):

| Layout change | Previous SDF-UNO v14 | Residual SDF-UNO v16 |
|---|---:|---:|
| Left minus equal | 112.65% | 104.27% |
| Right minus equal | **70.04%** | 77.72% |

The residual model's right-change direction is meaningful, but its amplitude is
still too small.  The left-change response remains worse than the no-response
reference.  Validation-only linear ensembling selected zero residual-model
weight for `ne`, `ni`, and `Te`, so the residual checkpoint is rejected before
making a conference accuracy claim.

## Interpretation

Condition residualization is a reasonable optimization device, but it does not
create information about asymmetric middle-coil translations that is absent
from the current regular-layout teachers.  With this dataset, SDF input
distinguishability is demonstrated, while broad asymmetric-layout accuracy is
not demonstrated.
