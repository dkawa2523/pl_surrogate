# UNO dimension vs SDF: matched-budget optimization

## Contract

- Surrogate family: UNO
- Representations: dimension and union SDF
- Optimizer seeds: 411, 823, 1237
- Coil counts: 2, 3, 4, 5, 6
- Objective: minimum feasible wafer-near `Dmax`
- Density constraint: mean density >= `1e17 m^-3`
- Objective domain: `r=0..20`, 200 uniform-radius bins, 10 wafer-near layers
- Sobol candidates: 128 per coil count
- BIPOP-style CMA evaluations: 1280 per coil count
- Global evaluations: 1408 per coil count, 7040 per representation and seed
- L-BFGS: six candidates per coil count, 20 maximum iterations at each beta stage
- Dimension geometry: equal spacing, equal height, equal size
- SDF geometry: unequal spacing, bounded linear height slope, bounded linear size slope

The global trial count is exactly matched. Strong-Wolfe L-BFGS uses a
convergence-dependent number of closure calls, so those calls are reported
separately rather than being represented as an equal trial budget.

## Best result by optimizer seed

| seed | dimension best | dimension Dmax | SDF best | SDF Dmax | paired SDF reduction |
|---:|---:|---:|---:|---:|---:|
| 411 | 2 coils | 13.9802% | 3 coils | 12.8241% | 8.27% |
| 823 | 2 coils | 13.1740% | 6 coils | 10.6270% | 19.33% |
| 1237 | 2 coils | 8.3589% | 3 coils | 6.9184% | 17.23% |

Across seeds, the selected-best `Dmax` is `11.8377% +/- 2.4818%` for the
dimension representation and `10.1232% +/- 2.4372%` for SDF (population
standard deviation). The reduction of the means is 14.48%.

The selected dimension result is consistently two coils. The selected SDF
count is not stable (`3, 6, 3`), so the evidence supports greater achievable
uniformity but does not establish one robust optimal SDF coil count.

## Throughput caveat

The seed-selected SDF candidates have lower mean flux and mean density on
average:

| representation | selected-best mean Dmax | mean Bohm flux | mean density |
|---|---:|---:|---:|
| dimension | 11.8377% | 5.9719e20 | 3.4110e17 |
| SDF | 10.1232% | 3.3359e20 | 1.8922e17 |

In particular, the SDF seed-823 optimum has mean density `1.0554e17 m^-3`,
just above the feasibility threshold. Therefore the matched-budget result
does not establish SDF superiority at equal throughput. An equal-flux or
equal-density constrained comparison is required for that claim.

## Local-polish accounting

| seed | dimension closure calls | SDF closure calls |
|---:|---:|---:|
| 411 | 1088 | 1274 |
| 823 | 1160 | 1318 |
| 1237 | 1200 | 1221 |

The candidate count and maximum L-BFGS iterations are identical. Closure-call
counts differ because strong-Wolfe line search evaluates the objective a
variable number of times.

## Validation status

All values are frozen-surrogate predictions. A callable high-fidelity ICP
solver is not available in this repository, so absolute validation error and
optimization regret remain pending.
