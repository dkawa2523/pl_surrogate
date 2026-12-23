# UNO structural-support suite v5

This suite is separate from v3/v4 and from all training/model code. It uses saved data and completed checkpoints only.

## The logical claim tested

1. **Dimension-UNO:** the controlled middle-coil coordinate is absent. All 26 physical layouts map to one unchanged input, so the actual model cannot define interpolation/extrapolation along that coordinate.
2. **SDF-UNO:** every layout has a distinct spatial input. This establishes representability, not automatically interpolation.
3. **Empirical structural support:** v5 tests support with global/local/worst-case SDF differences, pointwise training envelopes, and two physical gap coordinates.
4. **Inference behavior:** v5 then interprets the checkpoint response through Bohm physics and wafer-region changes.

## What the current case actually says

- The endpoint is no more novel than the most isolated training structure under mean, 95th-percentile, or maximum SDF-field difference.
- 99.84% of endpoint near-coil SDF cells are inside the pointwise training min-max.
- However, the endpoint right radial gap is 0.80 cm, below the observed three-coil training minimum of 3.30 cm. The controlled path leaves the equal-gap training cloud in the physical two-gap plane.
- Therefore the defensible wording is: **SDF removes the unrepresented geometry direction and enables structure-conditioned inference, but this case is not universally interpolation; the verdict depends on the stated structural metric.**

## Figure map

| Figure | Question | Direct axes / quantity | Intended use |
|---|---|---|---|
| M | Is the candidate close only on average, or also locally? | physical shift (cm) vs mean / p95 / max SDF difference (cm) | numerical calculation + data science |
| N | How much of the actual SDF-UNO input falls outside pointwise support? | physical shift (cm) vs cells outside train min-max (%) | representation support |
| O | Where is the endpoint outside the training envelope? | physical r-z space (cm) and envelope excess (cm) | spatial diagnosis |
| P | Is the geometry inside the training cloud in interpretable coordinates? | left and right coil edge gaps (cm) | semiconductor / geometry design |
| Q | Why does predicted Bohm flux change? | r-z maps of density, temperature, and total log response (%) | plasma physics |
| R | What changes at the wafer? | shift or wafer radius (cm) vs predicted flux change (%) | process engineering |

## Essential caveat

SDF makes the hidden deformation **representable**. Calling it **interpolation** requires a stated structural-support definition. Pointwise min-max coverage is marginal, and similarity to training inputs is not a prediction-accuracy certificate. There is no simulation truth for the deformed layouts.

## Reproduce

```powershell
python experiments/conference/scripts/plot_icp_uno_structural_support_suite_v5.py
```
