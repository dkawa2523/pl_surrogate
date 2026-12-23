# Height-only gradient validation

## Cases and result

The right panel changes only axial coil position. All three side lengths remain
at the anchor value 0.9982 cm, while axial offsets are -0.5 / 0 / +0.5 cm.

| Case | COMSOL change vs. anchor | SDF-UNO change vs. anchor | Dimension-UNO change vs. anchor |
|---|---:|---:|---:|
| Size-only gradient | 0.377% | 0.348% | 0.000% |
| Height-only gradient | 5.882% | 2.288% | 0.000% |

For the height-only case, the complete-profile relative L2 error is 3.353%
for SDF-UNO and 4.689% for Dimension-UNO. The SDF response direction cosine
against COMSOL is 0.991 and its response magnitude is 0.394 times COMSOL.
SDF-UNO therefore captures the radial direction of the height response but
still underestimates its amplitude.

Dimension-UNO reuses the anchor input and output because its descriptor has no
separate height value for each coil. The zero response is a representation
limitation, not an inability to call its inference program.

## Training-support and geometry QA

- Effective height parameters are 2.7936 / 3.2936 / 3.7936 cm, all inside the
  central 50% of the 48 v29 training structures (1.1845–3.8438 cm).
- Rasterized SDF widths are 1.000001 cm for all three coils; COMSOL geometry
  scale factors are exactly 1.0.
- SDF height centers are 17.300 / 17.800 / 18.300 cm, matching requested
  layout centers 17.2927 / 17.7927 / 18.2927 cm to grid resolution.
- COMSOL coil-domain and magnetic-fields coil selections are identical:
  `[5, 6, 8]`.
- All plotted arrays are finite and use the same 20 radial bins; the SVG was
  parsed and the rendered PNG was inspected.

The raw COMSOL execution record is
`artifacts/comsol_validation/uno_gradient_geometry_v32/run_manifest.json`.
