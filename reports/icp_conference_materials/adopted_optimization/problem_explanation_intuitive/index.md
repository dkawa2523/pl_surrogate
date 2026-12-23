# Intuitive optimization-problem figures

These figures explain the problem itself rather than how to read a particular result.
Each slide is limited to one message, uses English labels, and keeps explanatory text
outside the plotted data whenever possible.

## Recommended three-slide sequence

1. [What does this optimization do?](01_problem_in_one_picture.png)
2. [What does minimizing Dmax mean?](03_uniformity_objective_intuitive.png)
3. [Which candidates are rejected?](04_feasible_and_infeasible_designs.png)

## Full figure set

| Order | Figure | One-sentence message |
|---:|---|---|
| 1 | [Problem in one picture](01_problem_in_one_picture.png) | Change coil geometry and process conditions to flatten the wafer Bohm flux |
| 2 | [Optimized versus fixed quantities](02_what_changes_and_what_is_fixed.png) | Separate decision variables from the fixed comparison contract |
| 3 | [Uniformity objective](03_uniformity_objective_intuitive.png) | Minimize the worst deviation from the area-weighted wafer mean |
| 4 | [Feasible and infeasible designs](04_feasible_and_infeasible_designs.png) | Reject designs that violate side-length, gap, or density constraints |
| 5 | [Dimension versus SDF search spaces](05_dimension_vs_sdf_search_space.png) | SDF explores a wider family of coil layouts |
| 6 | [GEC-CCP-style problem setup](06_gec_ccp_style_problem_setup.png) | Connect the 2D field, evaluation band, radial objective, and decision variables |

All figures are provided as PNG, PDF, and editable SVG.

## Suggested narration

“We optimize the coil count, positions, heights, side lengths, and process conditions.
A frozen UNO predicts the plasma fields. The objective is the largest absolute
deviation of the wafer-near Bohm flux from its area-weighted mean. A candidate is
accepted only if it also satisfies the density, side-length, and coil-gap constraints.”

## Regeneration

```powershell
.\.venv-torch\Scripts\python.exe scripts\plot_icp_adopted_problem_intuitive.py
```

- [generator](../../../../scripts/plot_icp_adopted_problem_intuitive.py)
