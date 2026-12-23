# Validation report: ICP two-route accuracy v25

## Overall assessment

The experiment and reported numbers are ready to share. The intended conference claim is **not yet ready**: neither new route beats Dimension-UNO on all three locked COMSOL structures.

R2, the vacuum-referenced complex-EM causal route, is the only route worth continuing. It reduces the three-structure mean external error from 7.58% for SDF v14 to 5.69%, changes the left response direction from incorrect to correct, and improves the equal/right absolute profiles. It still underpredicts the structural-response amplitude and misses the left case criterion.

R1, the non-magnetic set-SDF route, fails. It produces almost no left/right response and should not be presented as an accuracy improvement.

## Methodology review

- Source population: 359 existing ignited cases; no COMSOL cases were added.
- Split: 287 train, 36 validation, 36 test using the existing structure groups.
- Group overlap between train/validation/test: zero.
- Model selection: validation Bohm-profile relative L2 only.
- Repeats: seeds 411, 823, and 1237 with the same frozen architecture and hyperparameters.
- External evaluation: the locked left/equal/right COMSOL profiles were read only by the evaluation stage.
- R1: shared per-coil SDF encoder, permutation-invariant mean/max aggregation, and a cross-fitted condition baseline plus learned geometry residual.
- R2: SDF-derived unit-current vacuum field, vacuum-to-complex-Aphi ridge reference plus residual, complex-Aphi-to-P_abs reference plus residual, then effective ni/Te profiles and deterministic Bohm flux.

## Internal structure-holdout results

| Route | Validation mean, 3-seed range | Test mean, 3-seed range |
|---|---:|---:|
| R1 set-SDF | 10.43--10.61% | 9.87--10.59% |
| R2 EM-causal | 4.42--4.88% | 3.16--3.64% |

R2 improves consistently across all three seeds. Its validation p90 remains 9.23--12.81%, so difficult held-out structures still exist.

## Locked external COMSOL results

| Structure | Dimension-UNO | SDF v14 | R1 set-SDF | R2 EM-causal |
|---|---:|---:|---:|---:|
| Left shift | 8.93% | 12.06% | 22.05% | 9.33% |
| Equal spacing | 1.44% | 2.74% | 13.83% | 1.87% |
| Right shift | 13.97% | 7.95% | 5.12% | 5.88% |
| Mean | 8.11% | 7.58% | 13.67% | 5.69% |

R2 is better than SDF v14 in every structure and better than Dimension-UNO only on the right profile. It is 0.40 percentage point worse than Dimension-UNO on the left profile and 0.43 point worse on the equal-spacing profile.

## Structural-response diagnostics

The response is each shifted profile minus the equal-spacing profile.

| Route | Shift | Response error | Predicted/COMSOL amplitude | Direction cosine |
|---|---|---:|---:|---:|
| SDF v14 | Left | 112.65% | 0.386 | -0.155 |
| SDF v14 | Right | 70.04% | 0.336 | 0.927 |
| R1 set-SDF | Left | 100.00% | 0.000014 | 0.017 |
| R1 set-SDF | Right | 100.00% | 0.000012 | 0.089 |
| R2 EM-causal | Left | 82.29% | 0.203 | 0.896 |
| R2 EM-causal | Right | 55.35% | 0.449 | 0.996 |

R2 fixes the response direction, which is the clearest benefit of the physical reference. The remaining error is predominantly attenuation: it transmits only 20% of the left and 45% of the right COMSOL response amplitude.

## Calculation and input spot checks

- Bohm identity reconstruction maximum relative discrepancy: `1.27e-7`.
- External metric CSV versus independent recomputation: `0.0` percentage-point maximum discrepancy.
- Equal-spacing per-coil input versus the dataset anchor: `0.0` maximum absolute discrepancy.
- Equal-spacing normalized condition discrepancy: `6.03e-8`.
- Equal-spacing vacuum-PCA discrepancy: `5.96e-7`.
- A 2.5 cm shift maps to 50 radial cells on the 0.05 cm source grid.

These checks rule out a mismatched anchor geometry, condition normalization, vacuum-field calculation, profile formula, or reported-metric calculation as the cause of the remaining left error.

## Visual review

- The profile comparison uses a common y-axis and identical physical units across all three structures.
- The error bar chart starts at zero and labels every value.
- The learning-curve figure marks the validation-selected epoch for every seed.
- PNG and SVG renders were inspected; axes, labels, legends, and annotations are readable and unclipped.

## Issues found

1. **High:** R2 does not meet the predeclared all-three-structures superiority criterion. The left external error remains above Dimension-UNO.
2. **High:** R2 response amplitude is strongly attenuated, especially for the left shift.
3. **High:** R1 collapses to an almost condition-only response despite the set-SDF encoder. Per-coil representation alone is not sufficient without a physical response carrier or asymmetric supervision.
4. **Medium:** R2 uses PCA latent supervision at 44x60 resolution. It demonstrates the causal-route value for Figure 00, but is not yet a full-resolution replacement for the four-field UNO.
5. **Medium:** R2 validation p90 remains above the 5% target even though mean test accuracy is good.

## Required conclusion

The data support this statement:

> A vacuum-referenced complex-EM causal path substantially improves SDF-based Bohm prediction and restores the direction of unseen structural response without adding COMSOL teachers, but the current residual head still attenuates the response and does not yet establish accuracy superiority over Dimension-UNO for every tested structure.

The data do not support claiming that the completed R2 model has already solved the left-shift case or that SDF is universally more accurate.
