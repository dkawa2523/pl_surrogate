# ICP UNO E1 versus Dimension conference optimization

Overall assessment: **Share with caveats**.

Both frozen seed-1237, 200-epoch models use the same 957-case dataset and the same derivative-free evaluation budget. The optimization minimizes the maximum local deviation of the wafer-near Bohm-flux profile subject to mean density >= 1e17 m^-3.

| Model | Selected coils | Dmax | Mean density [m^-3] | Spacing std [cm] | Height span [cm] | Size span [cm] |
|---|---:|---:|---:|---:|---:|---:|
| Formal Dimension | 3 | 17.380% | 4.0432e+17 | 0.000 | 0.000 | 0.000 |
| E1 causal EM | 3 | 32.892% | 2.2276e+17 | 0.246 | 0.817 | 0.427 |

Predicted E1 Dmax improvement relative to Dimension: **-89.26%**.

## Interpretation

- Dimension searches only layouts that its seven scalar inputs can distinguish: regular spacing, one height, and one size.
- E1 searches unequal ordered spacing and bounded height/size trends because those structures are explicitly supplied through union/per-coil SDF and quadrature-order-3 vacuum-field channels.
- Equal objective-evaluation counts make the numerical search budget comparable, although E1 has a higher-dimensional design space.
- This is a surrogate-stage optimization. The selected E1 design must be recalculated in COMSOL before making a physical-superiority or realized-regret claim.

## Validation

- E1 generated input versus training feature check passed: True.
- Equal search budget: True (8 evaluations/model).
- Selected candidates satisfy density and geometry constraints: True.
- Running-best histories are monotone by construction and independently checked: True.

## Assets

- [Optimized design comparison](10_optimized_design_comparison.png)
- [Coil-count comparison](11_coil_count_comparison.png)
- [Optimization convergence](12_optimization_convergence.png)
- [Optimization animation](13_e1_dimension_optimization_animation.gif)
- [Machine-readable summary](summary.json)
- [Dimension history](dimension_optimization_history.csv)
- [E1 history](e1_optimization_history.csv)
