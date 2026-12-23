# UNO half-size coil-clearance constrained optimization

## Contract

- seeds: 411, 823, 1237
- representations: dimension, union SDF
- coil counts: 2--6
- radial edge-clearance constraint: `gap >= 0.5 * max(adjacent coil sizes)`
- global trials: 7,040 per representation and seed
- objective: wafer-near `Dmax`, `r=0--20`, 200 uniform-radius bins, 10 layers
- density threshold: `1e17 m^-3`

## Seed-selected best results

| seed | dimension best | dimension Dmax | SDF best | SDF Dmax | paired SDF reduction |
|---:|---:|---:|---:|---:|---:|
| 411 | 2 coils | 13.980% | 2 coils | 12.211% | 12.66% |
| 823 | 2 coils | 13.193% | 6 coils | 12.518% | 5.12% |
| 1237 | 2 coils | 8.359% | 6 coils | 6.847% | 18.09% |

The seed-selected mean `Dmax` is `11.8441% +/- 2.4853%` for dimension and
`10.5252% +/- 2.6038%` for SDF. The difference of means is 1.3189 percentage
points, corresponding to an 11.14% reduction.

## Mean operating level of seed-selected candidates

| representation | mean Bohm flux | mean density |
|---|---:|---:|
| dimension | 5.9602e20 | 3.4053e17 |
| SDF | 4.2777e20 | 2.4220e17 |

SDF retains lower predicted throughput on average. This result establishes a
surrogate uniformity advantage under the density-threshold contract, not at
equal flux or equal density.

## Coil-count stability

Dimension selects two coils for all seeds. SDF selects `2, 6, 6`; therefore
the SDF uniformity advantage is consistent, while its optimal coil count is
not fully seed-stable.

All saved SDF best-by-count candidates pass the new clearance constraint. The
minimum independently recomputed margin across all 15 SDF candidates is
`3.9339e-06` in dataset-coordinate units.

## Validation

These are frozen-surrogate results. High-fidelity ICP validation remains
pending.
