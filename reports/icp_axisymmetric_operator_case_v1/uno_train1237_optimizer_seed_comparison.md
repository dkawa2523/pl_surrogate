# UNO optimizer-seed comparison on frozen training-seed 1237 checkpoints

## Experimental isolation

The dimension-UNO and SDF-UNO checkpoints trained with seed 1237 are frozen.
Only the optimizer seed changes: `2027`, `4099`, `8191`. This separates
optimization stochasticity from model-training stochasticity.

Common settings:

- coil counts: 2--6
- Sobol candidates: 128 per coil count
- BIPOP-CMA evaluations: 1,280 per coil count
- global trials: 7,040 per representation and optimizer seed
- L-BFGS: six candidates per coil count, identical maximum iterations
- radial objective: `r=0--20`, 200 uniform-radius bins, 10 wafer layers
- density threshold: `1e17 m^-3`
- radial clearance: `gap >= 0.5 * max(adjacent coil sizes)`
- SDF freedoms: unequal spacing, bounded height slope, bounded size slope

## Seed-selected results

| optimizer seed | dimension best | dimension Dmax | SDF best | SDF Dmax | paired SDF reduction |
|---:|---:|---:|---:|---:|---:|
| 2027 | 4 coils | 8.261% | 4 coils | 6.562% | 20.57% |
| 4099 | 3 coils | 8.199% | 6 coils | 6.409% | 21.83% |
| 8191 | 2 coils | 8.290% | 4 coils | 7.243% | 12.63% |

## Aggregate

| representation | mean best Dmax | population std | mean Bohm flux | mean density |
|---|---:|---:|---:|---:|
| dimension | 8.250% | 0.038% | 6.1322e20 | 3.4965e17 |
| SDF | 6.738% | 0.362% | 5.5177e20 | 3.1455e17 |

The difference of means is 1.512 percentage points, an 18.33% reduction.
The selected SDF candidates retain 89.98% of the dimension mean flux and
89.96% of the dimension mean density.

Dimension selects `4, 3, 2` coils and SDF selects `4, 6, 4`; the objective
advantage is consistent, while the selected coil count remains
optimizer-seed dependent.

All 15 SDF best-by-count candidates pass the hard clearance constraint. The
minimum independently recomputed margin is `3.2187e-06`.

## Interpretation

For the frozen seed-1237 model pair, SDF uniformity superiority is robust to
these three new optimizer initializations. This does not by itself establish
robustness to training-seed changes or high-fidelity ICP validation.
