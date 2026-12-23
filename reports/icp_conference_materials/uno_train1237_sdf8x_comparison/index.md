# Exact-8x SDF-UNO search versus fixed Dimension UNO

## Search contract

- Training checkpoint seed: 1237
- Optimizer seeds: 2027, 4099, 8191
- Dimension reference: existing 1x search, unchanged
- SDF 8x global search per seed: 5,120 Sobol + 51,200 CMA-ES = 56,320 trials
- SDF local polish: 24 candidates per coil count, 120 candidates per seed
- Coil count: 2--6
- Wafer band/range: 10 layers, r=0--20, 200 uniform-radius bins
- Density threshold: 1e17 m^-3
- Minimum edge gap: 0.5 times the larger adjacent coil size

## Main result

- Dimension best range: 8.20--8.29%
- SDF 1x best range: 6.41--7.24%
- SDF 8x best range: 4.89--5.23%
- SDF 8x wins: 3/3 paired optimizer seeds
- Median relative reduction versus Dimension: 37.9%
- 5% target reached: 1/3 seeds

The comparison establishes attainable surrogate optimum under the larger SDF
search budget. It does not establish high-fidelity ICP validity or local
perturbation robustness.
