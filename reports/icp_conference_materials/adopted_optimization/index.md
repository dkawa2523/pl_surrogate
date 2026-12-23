# ICP conference-adopted UNO optimization package

This directory is the official entry point for the conference-adopted
ICP–UNO Bohm-flux optimization case.

## Start here

- [Conference-adopted problem figures](conference_adopted_problem_figures/README.md)
- [Machine-readable figure manifest](conference_adopted_problem_figures/figure_manifest.csv)
- [Slide asset map](slide_asset_map.csv)
- [Adopted result summary](adopted_summary.csv)
- [Adopted case manifest](adopted_manifest.json)

The preferred single-slide problem overview is:

[![GEC-CCP-style ICP problem setup](conference_adopted_problem_figures/06_gec_ccp_style_problem_setup.png)](conference_adopted_problem_figures/06_gec_ccp_style_problem_setup.png)

## Adopted case definition

| Item | Adopted setting |
|---|---|
| Case ID | `ICP-UNO-Bohm-Conference-Adopted-v1` |
| Surrogate | UNO, training seed `1237` |
| Optimizer seed | `8191` |
| Compared representations | Dimension UNO and SDF-UNO |
| Coil-count search | `2–6` |
| Coil side-length range | `1.0–1.44492` |
| Adjacent edge-gap constraint | `gap >= 0.5 × max(adjacent coil sizes)` |
| Evaluation region | `r = 0–20`, 200 uniform-radius bins, wafer-near 10 layers |
| Mean-density constraint | `>= 1e17 m^-3` |
| Dimension global trials | `7,040` |
| SDF global trials | `56,320` |
| Validation status | Surrogate result; high-fidelity ICP reanalysis pending |

## Adopted optimization result

| Representation | Best coil count | Dmax | Mean Bohm flux | Mean density |
|---|---:|---:|---:|---:|
| Dimension UNO | 2 | 8.282% | 6.070e20 | 3.465e17 m^-3 |
| SDF-UNO, 8× search | 3 | **5.118%** | 5.082e20 | 2.888e17 m^-3 |

The adopted SDF result reduces Dmax by 3.164 percentage points, or 38.2%
relative to the adopted Dimension result.

## Recommended conference narrative

1. Define the optimization problem using
   [Problem in one picture](conference_adopted_problem_figures/01_problem_in_one_picture.png).
2. Define the comparison contract using
   [What changes and what is fixed](conference_adopted_problem_figures/02_what_changes_and_what_is_fixed.png).
3. Define Dmax using
   [Uniformity objective](conference_adopted_problem_figures/03_uniformity_objective_intuitive.png).
4. Explain feasibility using
   [Feasible and infeasible designs](conference_adopted_problem_figures/04_feasible_and_infeasible_designs.png).
5. Motivate SDF using
   [Dimension versus SDF](conference_adopted_problem_figures/05_dimension_vs_sdf_search_space.png).
6. Close the setup section with the
   [GEC-CCP-style overview](conference_adopted_problem_figures/06_gec_ccp_style_problem_setup.png).

## Adopted result figures and animations

| Purpose | Asset |
|---|---|
| Main Bohm-profile comparison | [Dimension versus SDF profile](../uno_train1237_sdf8x_conference/seed8191_size_min1/best_bohm_profile_dimension_vs_sdf.png) |
| Optimization history | [Convergence comparison](../uno_train1237_sdf8x_conference/seed8191_size_min1/optimization_convergence_dimension_vs_sdf.png) |
| Optimized geometry | [Coil-layout comparison](../uno_train1237_sdf8x_conference/seed8191_size_min1/best_coil_layout_dimension_vs_sdf.png) |
| Predicted spatial fields | [2D field comparison](../uno_train1237_sdf8x_conference/seed8191_size_min1/best_2d_fields_dimension_vs_sdf.png) |
| Coil-count comparison | [Best result by coil count](../uno_train1237_sdf8x_conference/seed8191_size_min1/size_min1_best_by_coil_count.png) |
| Feasible-condition yield | [Tolerance yield](../uno_train1237_sdf8x_conference/seed8191_size_min1/coil2to6_tolerance_yield.png) |
| Dimension animation | [GIF](../uno_train1237_sdf8x_conference/seed8191_size_min1/dimension/dimension_optimization_animation.gif) |
| SDF animation | [GIF](../uno_train1237_sdf8x_conference/seed8191_size_min1/union_sdf/union_sdf_optimization_animation.gif) |

## Technical references

- [Detailed problem-explanation figures](problem_explanation/index.md)
- [SDF explanation package](sdf_explanation/index.md)
- [Optimization constraints](optimization_constraints.md)
- [Source run](../../../runs/icp_axisymmetric_operator_case_v1/optimization_size_min1_uno_train1237_optseed8191)
- [Optimization implementation](../../../experiments/icp_stage4/scripts/optimize_bohm_flux_hybrid_cmaes_lbfgs_v1.py)
- [Conference asset generator](../../../scripts/build_icp_axisymmetric_bohm_conference_v1.py)
- [Problem-figure generator](../../../scripts/plot_icp_adopted_problem_intuitive.py)

## Interpretation boundary

This package reports the adopted surrogate-optimization result. It is not yet
a high-fidelity ICP-validated physical optimum. Claims about physical optimality,
experimental performance, manufacturing tolerance, or optimization regret must
remain pending until the same candidates are reanalyzed with the ICP solver.
