# E1 seed 1237 evaluation

## Overall assessment: Share with caveats

E1 completed the fixed 200-epoch training and was evaluated on the frozen 75 unknown structures. The inference/evaluation path passed the case-alignment, finite-value, identical-COMSOL-truth, and independent metric-recomputation checks. This is a valid single-seed interim result, not a three-seed superiority result.

## Unknown-structure accuracy

| Model | median ni error | p90 ni error | median Bohm error | p90 Bohm error |
|---|---:|---:|---:|---:|
| Dimension | 27.37% | 131.37% | 33.30% | 123.77% |
| Formal SDF | 7.10% | 32.44% | 8.34% | 32.08% |
| E1 | 6.47% | 37.48% | 10.08% | 38.32% |

E1 has lower per-case `ni` error than Dimension in 86.7% of the 75 paired cases and lower Bohm-profile error in 96.0%. Against Formal SDF, the corresponding win rates are 41.3% and 37.3%.

## Three fixed representative cases

| Structural change | E1 ni error | E1 Bohm-profile error |
|---|---:|---:|
| Unknown spacing | 49.62% | 41.42% |
| Unknown height / size | 2.63% | 7.13% |
| Coupled change | 3.99% | 7.37% |

## Methodology and checks

- Dataset: 957 cases with the fixed 685/136/136 split.
- Evaluation population: 75 pre-declared unknown-structure cases within the frozen test split; 25 per family.
- Field metric: physical-space relative L2 within the plasma mask.
- Bohm metric: relative L2 of the wafer-near 20-bin radial profile computed from `ni` and `Te` over 10 layers.
- Checkpoint selection: validation only; selected epoch 172. Test data was never used for training or selection.
- Exact case IDs align across all three models, and the saved COMSOL truth is bitwise identical in the three representative packs.
- Representative `ni` and Bohm errors were recomputed independently from saved arrays and match the CSV values.

## Required caveats

1. Only seed 1237 is evaluated here. Random-seed stability is unknown until the planned three-seed study is complete.
2. The formal controls and E1 share the same cases and split, but E1 adds EM auxiliary supervision; conclusions must be described as a model-design comparison, not representation-only causality.
3. This report does not yet include E2, structural optimization, or COMSOL verification of optimized candidates.
4. A visually plausible field is not sufficient evidence by itself; use the 75-case distributions and paired comparison as the main accuracy evidence.
