# Conference-adopted ICP optimization problem figures

This directory is the stable, presentation-ready entry point for the adopted
ICP–UNO Bohm-flux optimization problem figures.

All text inside the figures is in English. Labels and explanatory annotations
are positioned away from plotted curves, axes, and color scales.

## Recommended presentation order

| Slide | Figure | Purpose | PNG | PDF | SVG |
|---:|---|---|---|---|---|
| 1 | Problem in one picture | Introduce the design variables, surrogate, and target | [PNG](01_problem_in_one_picture.png) | [PDF](01_problem_in_one_picture.pdf) | [SVG](01_problem_in_one_picture.svg) |
| 2 | What changes and what is fixed | Define the comparison contract | [PNG](02_what_changes_and_what_is_fixed.png) | [PDF](02_what_changes_and_what_is_fixed.pdf) | [SVG](02_what_changes_and_what_is_fixed.svg) |
| 3 | Uniformity objective | Explain the area-weighted mean and Dmax | [PNG](03_uniformity_objective_intuitive.png) | [PDF](03_uniformity_objective_intuitive.pdf) | [SVG](03_uniformity_objective_intuitive.svg) |
| 4 | Feasible and infeasible designs | Explain side-length, coil-gap, and density constraints | [PNG](04_feasible_and_infeasible_designs.png) | [PDF](04_feasible_and_infeasible_designs.pdf) | [SVG](04_feasible_and_infeasible_designs.svg) |
| 5 | Dimension versus SDF | Explain the larger structural search space of SDF | [PNG](05_dimension_vs_sdf_search_space.png) | [PDF](05_dimension_vs_sdf_search_space.pdf) | [SVG](05_dimension_vs_sdf_search_space.svg) |
| 6 | GEC-CCP-style problem setup | Connect the 2D field, evaluation band, radial profile, and optimization statement | [PNG](06_gec_ccp_style_problem_setup.png) | [PDF](06_gec_ccp_style_problem_setup.pdf) | [SVG](06_gec_ccp_style_problem_setup.svg) |

## Recommended subsets

For a short three-slide explanation, use slides **1, 3, and 4**.

For a single overview slide, use slide **6**. It follows the established
GEC-CCP-style two-panel composition and is the preferred overview figure.

For a full problem-definition section, use slides **1–6** in order.

## Format selection

- Use **PNG** for PowerPoint previews and quick sharing.
- Use **PDF** for paper submission and LaTeX.
- Use **SVG** when text, colors, or layout must remain editable.

## Adopted case

- Case: `ICP-UNO-Bohm-Conference-Adopted-v1`
- Training checkpoint seed: `1237`
- Optimizer seed: `8191`
- Coil-count search: `2–6`
- Evaluation domain: `r = 0–20`, 200 uniform-radius bins, wafer-near 10 layers
- Minimum mean density: `1e17 m^-3`
- Minimum coil side length: `1.0`
- Minimum adjacent edge gap: `0.5 × max(adjacent coil sizes)`
- Validation status: surrogate result; high-fidelity ICP reanalysis pending

## Source and regeneration

The authoritative generator is
[plot_icp_adopted_problem_intuitive.py](../../../../scripts/plot_icp_adopted_problem_intuitive.py).
The editable working outputs remain in
[problem_explanation_intuitive](../problem_explanation_intuitive/index.md).

Regenerate the working outputs with:

```powershell
.\.venv-torch\Scripts\python.exe scripts\plot_icp_adopted_problem_intuitive.py
```

After regeneration, review every figure visually before updating this adopted
snapshot.
