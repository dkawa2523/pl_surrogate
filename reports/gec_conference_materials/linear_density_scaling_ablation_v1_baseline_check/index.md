# GEC-CCP linear-density scaling and cutoff ablation

## Protocol

- Frozen split: train 54 / validation 11 / test 13.
- Checkpoints selected only on validation.
- ne and ni remain linear; Te is log1p+z-score; phi is linear+z-score.
- Test metrics use the original unclipped physical truth.
- Lower clipping uses the same absolute threshold for ne and ni.

## Core numbers

| Model | Scheme | density error [%] | boundary [%] | charge/density [%] | negative ne/ni [%] |
|---|---|---:|---:|---:|---:|
| FFNO | z-score plasma | 1.636 | 3.757 | 1.287 | 1.440 |
| POD-DeepONet | z-score plasma | 1.716 | 2.008 | 1.481 | 0.000 |
| DenseMLP | z-score plasma | 4.356 | 6.756 | 0.457 | 0.000 |

## Reading the figures

1. `00_decision_summary`: absolute physical-space error; the highlighted bar is the best within each panel, not a universal winner.
2. `01_affine_scaler_comparison`: 100% is plasma-only z-score. Values below 100 improve that metric.
3. `02_lower_cutoff_tradeoff`: compare prediction error with the irreducible distortion introduced by clipping truth itself.

A cutoff is acceptable only if it improves predictive errors without creating a comparable space-charge distortion. Do not select it from density L2 alone.
