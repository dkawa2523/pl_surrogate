# CMA-ES + L-BFGS Bohm-flux representation comparison

Both frozen models use the same optimizer budget and the same density-constrained maximum-local-deviation objective.

| representation | coils | max local deviation | mean density [m^-3] | feasible | spacing std |
|---|---:|---:|---:|---|---:|
| dimension | 2 | 0.150294 | 1.3748e+17 | True | 0.0000 |
| union_sdf | 2 | 0.117365 | 5.6659e+17 | True | 0.0000 |

## Surrogate-stage result

- SDF predicted maximum-deviation improvement relative to dimension: `+21.91%`.
- Dimension searches regular equal-height layouts supported by its parameterization.
- Union SDF searches unequal spacing and a bounded constant-slope coil line.
- Dimension boundary diagnostics: `['rrc:near_lower_bound', 'rrce:near_upper_bound', 'zzc:near_lower_bound', 'pp:near_upper_bound']`.
- SDF boundary diagnostics: `['llcoil:near_lower_bound', 'rrc:near_lower_bound', 'zzc:near_lower_bound', 'pp:near_upper_bound', 'pp0:near_upper_bound']`.
- A boundary-active or variable-height SDF solution is outside the strongest support of the mainly equal-height training set and must be treated as an ICP candidate, not a validated optimum.

## ICP validation status

A callable high-fidelity ICP solver is not present in this repository. Therefore ICP validation error and optimization regret are not yet measured, and no physical superiority claim is made from surrogate scores alone.

- [Comparison figure](representation_comparison.png)
- [Comparison data](comparison_summary.csv)
- [Best one-dimensional Bohm profiles](best_1d_bohm_profile_comparison.png)
- [Dimension optimizer history](dimension/optimizer_history.png)
- [SDF optimizer history](union_sdf/optimizer_history.png)
- [Dimension candidates](dimension/icp_validation_manifest.csv)
- [SDF candidates](union_sdf/icp_validation_manifest.csv)