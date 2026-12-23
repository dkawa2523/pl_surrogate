# CMA-ES + L-BFGS Bohm-flux representation comparison

Both frozen models use the same optimizer budget and the same density-constrained maximum-local-deviation objective.

| representation | coils | max local deviation | mean density [m^-3] | feasible | spacing std |
|---|---:|---:|---:|---|---:|
| dimension | 4 | 0.000001 | 4.3483e+17 | True | 0.0000 |
| union_sdf | 4 | 0.019534 | 4.3231e+17 | True | 0.0644 |

## Surrogate-stage result

- SDF predicted maximum-deviation improvement relative to dimension: `-3641288.89%`.
- Dimension searches regular equal-height layouts supported by its parameterization.
- Union SDF searches unequal spacing and a bounded constant-slope coil line.
- Dimension boundary diagnostics: `['rrce:near_lower_bound', 'pp:near_lower_bound', 'pp0:near_lower_bound']`.
- SDF boundary diagnostics: `['llcoil:near_upper_bound', 'zzc:near_lower_bound', 'pp:near_upper_bound', 'coil_size_max:near_upper_bound']`.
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