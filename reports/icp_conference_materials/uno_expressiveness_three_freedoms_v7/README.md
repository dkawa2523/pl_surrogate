# UNO three hidden geometry freedoms v7

This expanded replacement for v6 covers the three geometry freedoms absent from the seven-scalar Dimension input:

- unequal coil spacing;
- individual coil size (the Dimension vector only has one common size);
- individual coil axial position / height (the Dimension vector only has one common height).

Each column shows the physical intervention, the actual SDF-input change, and the completed-checkpoint wafer response. Dimension-UNO remains unchanged because its seven-number input is held fixed.

The figure demonstrates representation-dependent responsiveness, not prediction accuracy. The deformed layouts have no simulation truth.

## Reproduce

```powershell
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\plot_icp_uno_three_geometry_freedoms_v7.py
```
