# Simple-geometry validation report

Overall assessment: **Share with caveats**.

The calculation is a single-seed, fixed-checkpoint validation. The COMSOL cases were not added to training or checkpoint selection.

| Intervention | Dimension | Formal SDF | E1 causal EM |
|---|---:|---:|---:|
| Unequal spacing: middle -2.5 cm | 16.81% | 9.63% | 7.97% |
| Unequal spacing: middle +2.5 cm | 23.77% | 6.08% | 4.66% |
| Size only: 0.60 / 1.00 / 1.40 cm | 15.23% | 9.03% | 2.87% |
| Height only: -0.25 / 0 / +0.25 cm | 15.03% | 5.37% | 3.92% |

## Interpretation

- Median Bohm-profile error over the four interventions is 16.02% for Dimension, 7.56% for Formal SDF, and 4.29% for E1.
- E1 has the lowest absolute Bohm-profile error in all four simple interventions.
- For full-field ion density, E1 is better than Formal SDF in three of four interventions; Formal SDF is better for the mild height gradient.
- For spacing response itself, E1 reduces delta error from 93.1% to 73.4% on the left shift and from 51.8% to 42.7% on the right shift, but neither is yet a high-fidelity delta model.
- On the mild height gradient, Formal SDF follows the response direction better than E1 (cosine 0.966 versus 0.424); E1's lower absolute Bohm error partly reflects its better anchor prediction.
- The size-gradient COMSOL response is only 0.38%, so that case demonstrates absolute prediction accuracy more than structural-response fidelity.

## Verified checks

- COMSOL manifests complete: True.
- COMSOL anchor profiles agree across the historical sources: 0.000e+00% relative L2.
- Dimension predictions are bitwise identical for all four interventions: True.
- All profile values are finite: True.
- Profile relative-L2 errors were recomputed directly from the saved 20-bin COMSOL and prediction arrays.
- Full-field ne, ni, Te, and phi errors use the same physical-space plasma mask for every model.

## Required caveats

- These are four validation points, not proof of accuracy over the continuous design space.
- Seed 1237 alone cannot establish seed-robust superiority.
- A flat Dimension response means an input-representation collision, not failure to execute inference.
- The size-gradient COMSOL response is small, so absolute profile accuracy is more informative than its normalized response-error ratio.
