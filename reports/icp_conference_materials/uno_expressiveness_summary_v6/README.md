# UNO expressiveness summary v6

## Recommended use

Use this as the first and main figure for a general conference audience. It combines the strongest parts of the earlier figures into one evidence chain:

1. the same physical coil layouts are shown for both models;
2. Dimension-UNO receives the same seven-number vector, while SDF-UNO receives different spatial fields;
3. the completed Dimension checkpoint predicts no change, while the completed SDF checkpoint changes its wafer prediction.

The intended conclusion is **representation-dependent responsiveness**, not SDF interpolation or prediction accuracy. Training-support figures such as v5 P/N should follow only if the audience needs the interpolation/extrapolation discussion.

## Reproduce

```powershell
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\plot_icp_uno_expressiveness_summary_v6.py
```
