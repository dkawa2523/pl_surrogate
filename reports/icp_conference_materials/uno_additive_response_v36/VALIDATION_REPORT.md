# Validation report: generic per-coil height-response improvements

## Overall assessment: share with caveats

Two geometry-general changes were implemented without adding COMSOL teacher
cases or a PDE/physics-residual loss:

1. **v35 query-aware operator** — per-coil SDF and analytic per-coil vacuum
   fields, query/condition-aware late aggregation, and paired structural
   response learning.
2. **v36 additive-response operator** — a frozen v29 global backbone plus one
   shared local response operator applied to every coil and summed as a
   permutation-invariant set.

Both experiments use the existing 359 labelled cases and the existing
structure-group split.  The two height-gradient COMSOL cases are excluded from
gradient updates, early stopping, checkpoint/seed selection, calibration, and
post-processing.  They were inspected between the v35 and v36 architecture
iterations, so the v36 result is development validation, not an untouched
final test.

## Main numerical result

### Three-seed external height validation

| Case | Dimension-UNO L2 | SDF v29 L2 | SDF v36 L2 | v29 response gain | v36 response gain |
|---|---:|---:|---:|---:|---:|
| Equal height | 1.440% | 1.226% | **1.129%** | — | — |
| Mild height gradient | 1.907% | 1.758% | **1.741%** | 0.416 | 0.417 |
| Strong height gradient | 4.689% | **3.353%** | 3.365% | 0.394 | 0.396 |

The mean external profile error changes from 2.113% for v29 to 2.079% for
v36.  This is a small 1.6% relative improvement, driven mainly by the anchor.
It is not a meaningful improvement in differential-height response.

The response direction remains accurate: cosine similarity is 0.989/0.990
for v36.  The response magnitude remains only 0.417/0.396 of COMSOL.  The
generic changes therefore preserve the already-correct direction but do not
recover the missing amplitude.

### Seed-paired stability

No seed shows a material response-gain improvement relative to its matching
v29 seed.  For the stronger height case:

| Seed | v29 | query-aware v35 | additive v36 |
|---:|---:|---:|---:|
| 411 | 0.495 | 0.469 | 0.499 |
| 823 | 0.347 | 0.323 | 0.345 |
| 1237 | 0.355 | 0.358 | 0.361 |

This paired comparison is more trustworthy than comparing one new seed with
the old three-seed ensemble.

## Internal holdout result

Mean Bohm-profile relative-L2 error across three seeds:

| Model | Validation | Test |
|---|---:|---:|
| v29 | 1.996% | 1.424% |
| v35 | **1.931%** | 1.407% |
| v36 | 1.962% | **1.343%** |

The new operators improve ordinary structure-group holdout performance, and
their internal paired response gains are near one.  The failure is specific to
transferring that sensitivity to the unseen within-structure differential
height mode.

## Methodology and data limitation

All 60 labelled structures have exactly one active-coil height value within a
structure; none varies one coil height independently of the others.  The
training data constrain the common mode `(1, 1, 1)` but not the differential
mode `(-1, 0, +1)`.

SDF can represent the differential geometry and both v29/v36 respond in the
correct direction.  However, with no labelled differential mode and no
physics constraint, its amplitude is not identifiable from the supervised
data alone.  Extra architecture and paired losses choose an extrapolation but
cannot make that extrapolation unique.

## QA checks

- Per-coil analytic Aphi/Br/Bz fields sum back to the existing total vector
  field with a maximum relative discrepancy below 0.001% across all 60
  structures.
- All saved NPZ arrays are finite and use the expected 3 cases × 20 radial
  bins.
- Every plotted profile error and response metric was independently recomputed
  from `comparison_arrays.npz` and matched the CSV values to `1e-10`.
- Four SVG files parse successfully; all four PNG exports were visually
  inspected at their delivered size.

## Conference-use conclusion

The defensible statement is:

> SDF provides the input representation needed to describe unseen per-coil
> height combinations and predicts the direction and scaling trend of the
> response, whereas the dimension model is invariant.  With the current
> common-height-only teacher set, however, the differential response amplitude
> is underestimated and higher accuracy is not yet demonstrated.

It is not defensible to claim that v35 or v36 has solved differential-height
accuracy.  The current result separates **representability** from
**quantitatively validated generalization**.
