# UNO left/equal/right unequal-spacing comparison

The middle coil is evaluated at `-2.5 cm`, the
original equal-spacing position, and `+2.5 cm`.
Both shifted COMSOL cases are validation-only and were not added to training.

## Main figures

- `00_left_equal_right_direct_comparison.svg`: geometry, absolute Bohm profile,
  and profile relative-L2 error for all three layouts.
- `01_left_right_response_from_equal.svg`: left/right changes from the anchor.
- `02_left_equal_right_full_field_accuracy.svg`: `ne`, `ni`, `Te`, `phi`
  full-field errors.
- `03_left_right_electron_density_change_maps.svg`: spatial COMSOL/SDF density
  response and residual.

## Reproduce

```powershell
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\compare_icp_uno_left_right_spacing_comsol_v2.py
```
