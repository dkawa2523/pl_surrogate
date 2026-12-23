# Chart contract: size-only versus height-only coil gradients

- Analytical question: With all coil sizes held at the anchor value, does a left-to-right height gradient produce a COMSOL-visible Bohm-flux response, and does the fixed SDF-UNO respond while Dimension-UNO remains unchanged because it has no per-coil height descriptor?
- Cases: equal-size/equal-height anchor; size-only gradient 0.60 / 1.00 / 1.40 cm; height-only gradient with anchor sizes and axial offsets -0.5 / 0 / +0.5 cm.
- Training support: effective height parameters 2.7936 / 3.2936 / 3.7936 cm are inside the central 50% of the 48 v29 training structures (1.1845–3.8438 cm). No height-gradient COMSOL label was used for training.
- Chart family and variant: geometry strip plus small-multiple ordered radial line comparisons, using the existing `00` layout and 20 common wafer-radius bins.
- Delivery surface: reproducible standalone SVG and PNG from experiment-only scripts; output directory `uno_local_field_height_only_v33`.
- Palette and non-color encoding: COMSOL black solid, local-field SDF v29 blue solid, Dimension-UNO grey dashed; coils use ordered orange tones with direct size labels.
- Scale policy: one shared linear Bohm-flux y-axis across all three panels and shared geometry axes.
- QA: validate COMSOL domain propagation, equal height-case coil widths, requested offsets on the SDF grid, grid and finite-array equality, anchor reproduction, SVG parsing, and final PNG inspection.
