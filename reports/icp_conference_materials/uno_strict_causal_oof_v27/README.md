# Strict causal OOF ICP experiment v27

No COMSOL cases were added. Geometry-dependent information is forced through
`Aphi -> P_abs -> profile`, and downstream stages were trained with
structure-group OOF upstream predictions.

## Locked external result

- Strict causal OOF mean error: 7.22%.
- Per structure: left 13.00%, anchor 4.53%, right 4.13%.
- External left/equal/right profiles were not used for architecture selection.

## Files

- `00_strict_causal_comsol_comparison.svg`: direct profile and structure comparison.
- `01_external_error.svg`: per-structure error.
- `internal_metrics.csv`: existing structure-holdout accuracy.
- `pabs_causal_intervention.csv`: whether the final model actually depends on P_abs.
- `external_response_metrics.csv`: shift-minus-anchor response fidelity.
