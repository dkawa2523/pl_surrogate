# 1D Bohm flux: COMSOL vs UNO inference

- Main overlay: `00_bohm_flux_1d_comsol_vs_uno.svg`
- Pointwise error: `01_bohm_flux_1d_pointwise_error.svg`
- Numeric profiles: `bohm_flux_1d_profiles.csv`

The comparison uses the accepted SDF-UNO v14 external evaluation and the
unchanged Dimension-UNO checkpoint. Bohm flux is computed identically for
COMSOL and inference as `Gamma_B = ni * sqrt(e * Te / m_Ar+)`, averaged over
the 10 plasma-grid layers nearest the wafer and aggregated into 20 equal-area
radial bins. The shifted COMSOL cases are validation-only and were not added
to training.

Three-case mean relative-L2 error:

- Dimension-UNO: 8.11%
- SDF-UNO: 7.58%
