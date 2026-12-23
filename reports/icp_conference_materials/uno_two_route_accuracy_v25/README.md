# Two-route ICP accuracy experiment v25

No COMSOL training cases were added. Both routes used the existing 287/36/36 structure split and seeds 411, 823, 1237.

## Result

- R1 set-SDF external error: left 22.05%, equal 13.83%, right 5.12%.
- R2 EM-causal external error: left 9.33%, equal 1.87%, right 5.88%.
- R2 mean internal test error across seeds: 3.38%.
- R2 fixes the left/right response direction, but response amplitude remains attenuated; it does not yet pass the predeclared all-three-structures criterion.

## Files

- `00_bohm_flux_two_route_comsol_comparison.svg`: COMSOL and all model profiles.
- `01_external_error_by_structure.svg`: direct error comparison.
- `02_validation_learning_curves.svg`: validation-only model selection.
- `external_metrics.csv`: absolute profile errors.
- `external_response_metrics.csv`: shift-minus-anchor response diagnostics.
- `evaluation_summary.json`: complete numeric summary.
