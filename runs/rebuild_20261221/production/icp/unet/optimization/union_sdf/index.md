# Coil-count-specific SDF optimization

Center parameterization: `direct_ordered`. The surrogate receives the rendered union SDF/source fields, not the center coordinates.

The objective is the maximum local wafer Bohm-flux deviation over r=0--20 cm, subject to mean density >= 1e+17 m^-3.

| coils | optimized centers | seed | max deviation | mean density | feasible |
|---:|---:|---:|---:|---:|---|
| 2 | 2 | 823 | 0.049529 | 1.1049e+17 | True |
| 3 | 3 | 1237 | 0.052838 | 1.1026e+17 | True |
| 4 | 4 | 1237 | 0.055583 | 1.1583e+17 | True |
| 5 | 5 | 411 | 0.054070 | 1.0175e+17 | True |
| 6 | 6 | 1237 | 0.063670 | 1.7188e+17 | True |

## Interpretation

5 of 5 selected designs meet the density threshold.

The maximum-slot result is nested: a design with capacity N may activate any trained topology from 2 through N, so increasing capacity cannot make the reported optimum worse.

Results from a different radial interval are not directly comparable because both the profile mean and maximum deviation are recomputed on the requested interval.

These are surrogate candidates, not yet verified physical optima; high-fidelity ICP validation is required before making a physics claim.

- [Summary figure](hierarchical_optimization_summary.png)
- [Seed summary](seed_summary.csv)
- [Best by coil count](best_by_coil_count.csv)
- [Nested maximum-slot comparison](nested_capacity_summary.csv)
- [ICP validation candidates](icp_validation_candidates.csv)

ICP validation remains pending because no callable high-fidelity solver is present in this repository.