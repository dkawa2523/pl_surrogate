# Three geometry cases with COMSOL truth overlay

The requested v7-style three-case figure now uses the absolute wafer Bohm-ion-flux distribution in its bottom row.

- x axis: wafer radius `r` in cm
- y axis: absolute Bohm ion flux in `1e20 m^-2 s^-1`
- black solid line: COMSOL 6.4 truth
- orange dashed line: SDF-UNO
- blue dotted line: Dimension-UNO

All three panels use the same radial bins and y-axis limits. The Dimension-UNO curve is identical because its seven scalar inputs are unchanged.

The source profiles are the validated arrays in:

`C:\Users\user\Desktop\pl_surrogate\reports\icp_conference_materials\uno_three_geometry_comsol_validation_v1\comparison_arrays.npz`

## Reproduce

```powershell
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\plot_icp_uno_three_geometry_truth_overlay_v8.py
```
