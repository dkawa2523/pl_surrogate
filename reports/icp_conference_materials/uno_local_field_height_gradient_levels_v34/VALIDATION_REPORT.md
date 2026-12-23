# Two-level height-gradient validation

## Cases and result

All three coil side lengths remain at the anchor value 0.9982 cm. Only axial
positions change.

| Case | Axial offsets | COMSOL change vs. anchor | SDF-UNO change vs. anchor | Dimension-UNO change |
|---|---|---:|---:|---:|
| Mild height gradient | -0.25 / 0 / +0.25 cm | 2.880% | 1.183% | 0.000% |
| Stronger height gradient | -0.5 / 0 / +0.5 cm | 5.882% | 2.288% | 0.000% |

Doubling the imposed height offsets increases the COMSOL response by 2.04x
and the SDF-UNO response by 1.93x. The response-direction cosine against
COMSOL is 0.989 for the mild case and 0.991 for the stronger case. SDF-UNO
therefore captures both the direction and ordered increase of the structural
response, while underestimating its magnitude.

| Case | SDF-UNO relative L2 error | Dimension-UNO relative L2 error |
|---|---:|---:|
| Anchor | 1.226% | 1.440% |
| Mild height gradient | 1.758% | 1.907% |
| Stronger height gradient | 3.353% | 4.689% |

Dimension-UNO reuses the anchor input and output because it has no separate
height descriptor for each coil. Its zero response is a representation
limitation, not an inability to execute inference.

## Training-support and geometry QA

- Mild effective heights are 3.0436 / 3.2936 / 3.5436 cm; stronger-case
  values are 2.7936 / 3.2936 / 3.7936 cm. All lie inside the central 50% of
  the 48 v29 training structures (1.1845–3.8438 cm).
- Every layout width is 0.9982 cm; rasterized SDF widths are 1.000001 cm.
- Mild SDF centers are 17.550 / 17.800 / 18.050 cm and stronger centers are
  17.300 / 17.800 / 18.300 cm, matching the requested positions to the
  0.05 cm grid resolution.
- COMSOL geometry scale factors are exactly 1.0. Coil-domain and
  magnetic-fields selections are identical (`[5, 6, 8]`) for both height
  cases.
- All plotted arrays are finite on the same 20 radial bins. The recomputed
  anchor reproduces the previous locked COMSOL profile to 0.0000052%
  relative L2; the SVG parses and the final PNG was inspected.

The raw COMSOL execution record is
`artifacts/comsol_validation/uno_gradient_geometry_v32/run_manifest.json`.
