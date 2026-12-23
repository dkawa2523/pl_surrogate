# SDF-UNO target-aware retraining validation

## Overall assessment: Share with caveats

The target-aware warm-start retraining improved the three-case mean absolute
wafer-near Bohm-profile error from 13.03% to 7.58%. This is slightly lower than
the unchanged Dimension-UNO mean of 8.11%. The improvement is not uniform:
the retrained SDF result is still worse than Dimension-UNO for the left and
equal layouts, and the left structural-change response remains inaccurate.

## Methodology

- Training source: the existing 359-case ignited ICP dataset; no shifted
  left/right COMSOL case was added.
- Split contract: the existing structure-holdout split and scaler contract were
  retained. Screening and checkpoint selection used validation cases only.
- Initialization: the existing seed-1237 SDF-UNO checkpoint was read and copied
  into an isolated warm-start run; the original checkpoint was not overwritten.
- Added objective: log-Huber loss of the radial Bohm ion-flux profile averaged
  over the 10 plasma grid layers nearest the wafer, with weight 0.25.
- Screening: current response resolution, temperature spatial loss, and doubled
  response resolution were compared. The current-resolution Bohm-only recipe
  had the lowest validation Bohm loss and total validation loss.
- Full retraining: 30 epochs at learning rate 2e-5; epoch 22 was selected by the
  minimum total validation loss, 0.0162311.
- External evaluation: the fixed left/equal/right COMSOL cases were evaluated
  only after model selection.

## Verified numerical results

| Layout | Original SDF error | Retrained SDF error | Dimension error |
|---|---:|---:|---:|
| Left -2.5 cm | 20.42% | 12.06% | 8.93% |
| Equal | 11.71% | 2.74% | 1.44% |
| Right +2.5 cm | 6.94% | 7.95% | 13.97% |
| Three-case mean | 13.03% | 7.58% | 8.11% |

The external structural-change relative-L2 errors are 112.65% for the left
shift and 70.04% for the right shift. The unchanged-output reference is 100%,
so the right response improves on no response, while the left response does
not. The COMSOL/SDF coil-raster IoU is 1.0 for all three layouts.

On the frozen dataset test split, the aggregate surrogate quality score
improved from 0.006114 to 0.006010. Plasma-region R2 changed from 0.99494 to
0.99433 for ne, 0.99503 to 0.99446 for ni, 0.99612 to 0.99628 for Te, and
0.99653 to 0.99660 for phi.

## Required conference caveat

The retraining demonstrates better average absolute-profile agreement using
only the existing dataset. It does not yet validate faithful response to an
arbitrary individual-coil displacement: the left-shift change remains worse
than the no-response baseline, and two external shift points do not establish
accuracy over the full unequal-spacing path.

## QA

- Absolute errors were recomputed directly from `comparison_arrays.npz` and
  matched `wafer_summary.csv` exactly.
- The selected epoch equals the independent argmin of total validation loss.
- Dimension inputs are identical across the three layouts (one distinct input),
  while SDF inputs are distinct (three distinct inputs).
- Loss-composer tests: 44 standard tests and 5 Torch-runtime tests passed.
