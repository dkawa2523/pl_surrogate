# UNO unequal-spacing direct comparison v9

This package focuses on two structures at identical operating conditions:

1. the original equal-spacing training layout `case_g023_op03`;
2. the existing COMSOL-validation layout with only the middle coil shifted
   `2.5 cm` to the right.

No COMSOL case was added to training and no model, loss, input channel, split,
or checkpoint was changed.

## Figure meanings

- `00_original_vs_unequal_spacing_direct.svg`: absolute wafer profiles and the
  direct profile-error reversal between the original and shifted structures.
- `01_unequal_spacing_response_from_original.svg`: response from the original
  layout; Dimension is zero, SDF is non-zero but underestimates COMSOL.
- `02_two_structure_full_field_accuracy.svg`: full-field relative L2 errors for
  `ne`, `ni`, `Te`, and `phi` on both structures.

## Reproduce

```powershell
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\plot_icp_uno_unequal_spacing_direct_comparison_v9.py
```
