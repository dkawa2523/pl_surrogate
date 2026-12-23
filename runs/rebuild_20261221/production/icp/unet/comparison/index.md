# Dimension vs union-SDF validation

The search covered 2, 3, 4, 5, 6 coils and radii from 0 to 20 cm. Both objectives use 200 uniform_radius bins and 10 wafer layers. Feasible designs require mean density of at least 1e+17 m⁻³.

Field errors cover 36 held-out ICP cases in the plasma region. The table averages each field's median and 90th percentile across the four targets.

| Input | Feasible designs | Best coils | Minimum predicted deviation | Mean median relative L2 | Mean p90 relative L2 |
|---|---:|---:|---:|---:|---:|
| dimension | 5/5 | 2 | 0.154096 | 0.076070 | 0.116367 |
| union_sdf | 5/5 | 2 | 0.049529 | 0.111079 | 0.156524 |

The optimizations used different layout parameterizations. Candidate-specific errors and regret require external ICP solver measurements.

- [Summary figure](representation_validation_summary.png)
- [Optimization comparison](optimization_comparison.csv)
- [Held-out ICP error comparison](heldout_icp_error_comparison.csv)
- [Optimized-candidate validation manifest](optimized_candidate_icp_validation_manifest.csv)