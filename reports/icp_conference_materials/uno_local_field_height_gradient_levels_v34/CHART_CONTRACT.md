# Chart contract: two levels of height-only coil gradients

- Analytical question: With all coil sizes fixed at the anchor value, how do COMSOL, fixed SDF-UNO, and Dimension-UNO respond as the left-to-right height gradient increases from zero to ±0.25 cm and ±0.5 cm?
- Cases: equal-size/equal-height anchor; mild height-only gradient -0.25 / 0 / +0.25 cm; stronger height-only gradient -0.5 / 0 / +0.5 cm. All coil side lengths remain 0.9982 cm.
- Training support: effective height parameters are 3.0436 / 3.2936 / 3.5436 cm for the mild case and 2.7936 / 3.2936 / 3.7936 cm for the stronger case. All are inside the central 50% of the 48 v29 training structures (1.1845–3.8438 cm).
- Chart family and variant: geometry strip plus three ordered small-multiple radial-line comparisons using 20 common wafer-radius bins.
- Delivery surface: reproducible standalone SVG and PNG from experiment-only scripts; output directory `uno_local_field_height_gradient_levels_v34`.
- Palette and non-color encoding: COMSOL black solid, local-field SDF v29 blue solid, Dimension-UNO grey dashed; direct geometry labels and ordered orange coil tones.
- Scale policy: one shared linear Bohm-flux y-axis and common radial/axial geometry limits across all panels.
- QA: validate COMSOL selection propagation; factor-1.0 coil sizes; requested centers on the 0.05 cm SDF grid; training-support membership; common finite arrays; anchor reproduction; SVG parsing; and final PNG inspection.
