# Validation report: local-field SDF v29 on coil size and height

## Overall assessment

The fixed v29 ensemble was evaluated against completed COMSOL 6.4 cases. No retraining or external-case model selection was performed.

- v29 anchor reproduction error: 0.00000000%
- COMSOL manifest complete: True
- COMSOL magnetic-field coil domains match the geometry coil domains in all three cases.
- The v29 mask/SDF layout and analytical-vacuum layout use the same x1.6 size factor and +1.5 cm axial displacement as COMSOL.
- All plotted profiles contain 20 finite radial bins on one shared scale.

## Profile accuracy

| case | Dimension-UNO relative L2 | Local-field SDF v29 relative L2 |
|---|---:|---:|
| anchor | 1.440% | 1.226% |
| individual_size | 1.141% | 1.170% |
| individual_height | 4.420% | 1.720% |

## Response fidelity

| case | magnitude ratio | direction cosine |
|---|---:|---:|
| individual_size | 0.683 | 0.934 |
| individual_height | 0.832 | 0.988 |

## Required caveat

These are two pre-existing external geometry cases. They are useful direct checks but are not a statistical guarantee for arbitrary unseen coil size or height changes.
