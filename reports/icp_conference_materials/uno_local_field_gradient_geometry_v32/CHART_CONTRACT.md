# Chart contract: coil-gradient geometry validation

- Analytical question: With the trained v29 ensemble fixed, does a left-to-right individual-coil size gradient produce a COMSOL-visible Bohm-flux change, and if that change is below 2% relative L2, does adding a left-to-right axial-height gradient produce a clearer response?
- Cases: anchor; size gradient with side lengths 0.60, 1.00, and 1.40 cm; conditionally, size plus height gradient with axial offsets -0.5, 0, and +0.5 cm. Effective height parameters are 2.7936, 3.2936, and 3.7936 cm, all inside the central 50% of the v29 training-structure distribution (1.1845–3.8438 cm). Each size and height shift lies exactly on the 0.05 cm SDF grid.
- Chart family and variant: Geometry strip plus small-multiple ordered radial line comparisons, matching the existing `00` layout.
- Data sufficiency: 20 common radial bins per case for COMSOL, fixed Dimension-UNO, and the fixed three-seed local-field SDF v29 ensemble. Plotting is blocked on missing/non-finite bins or mismatched grids.
- Conditional gate: Add the size-plus-height case when the size-gradient COMSOL Bohm profile changes by less than 2.0% relative L2 from the anchor.
- Delivery surface: Reproducible standalone SVG and PNG from experiment-only scripts.
- Palette and non-color encoding: COMSOL black solid, v29 blue solid, Dimension-UNO grey dashed; changed coils use ordered orange tones and direct size/height labels.
- Scale policy: One shared linear Bohm-flux y-axis across panels, no dual axes. Geometry panels share radial and axial limits.
- QA: Validate COMSOL coil-domain propagation, exported grid equality, exact v29 anchor reproduction, independent metric recomputation, SVG parsing, and final PNG inspection.
