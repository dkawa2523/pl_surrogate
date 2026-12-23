# v32 gradient-geometry validation

## Decision rule and cases

The size-only COMSOL case was evaluated first. Its Bohm-flux profile changed
by 0.377% relative to the equal-size/equal-height anchor, below the
pre-declared 2.0% gate. The combined size-height gradient was therefore run.

| Case | Left / middle / right coil | COMSOL change vs. anchor | SDF-UNO change vs. anchor | Dimension-UNO change vs. anchor |
|---|---|---:|---:|---:|
| Size gradient | size 0.60 / 1.00 / 1.40 cm | 0.377% | 0.348% | 0.000% |
| Size + height gradients | same size; z offset -0.5 / 0 / +0.5 cm | 6.209% | 2.096% | 0.000% |

Dimension-UNO has no descriptor for a different size or height at each coil,
so these cases reuse its anchor input and output. This is a representation
limitation, not a claim that the inference program cannot be called.

## Absolute profile accuracy

| Case | SDF-UNO relative L2 | Dimension-UNO relative L2 |
|---|---:|---:|
| Anchor | 1.226% | 1.440% |
| Size gradient | 0.973% | 1.269% |
| Size + height gradients | 3.831% | 4.989% |

For the combined case, the SDF response direction cosine against COMSOL is
0.983, while its response magnitude is 0.342 times COMSOL. Thus it captures
the radial direction of change but underestimates the amplitude; this figure
supports higher structural expressiveness, not validated high-accuracy
extrapolation.

## QA

- All three COMSOL 6.4 solves completed successfully.
- The geometry coil-domain selection and magnetic-fields coil selection are
  identical (`[5, 6, 8]`) for every case.
- SDF rasterized widths are 0.600001 / 1.000001 / 1.400002 cm; combined-case
  centers are 17.300 / 17.800 / 18.300 cm, matching the requested layouts to
  grid resolution.
- Every individual size lies inside the v29 training range. The effective
  height parameters 2.7936 / 3.2936 / 3.7936 cm all lie inside the central
  50% of the 48 training structures (1.1845–3.8438 cm).
- The recomputed anchor COMSOL profile reproduces the previous validation
  profile to 0.0000052% relative L2.
- All plotted numeric arrays are finite, radial bins are strictly increasing,
  and the SVG parses successfully.

The authoritative raw execution record is
`artifacts/comsol_validation/uno_gradient_geometry_v32/run_manifest.json`.
The training-height quantile audit is saved in `training_height_support.json`.
