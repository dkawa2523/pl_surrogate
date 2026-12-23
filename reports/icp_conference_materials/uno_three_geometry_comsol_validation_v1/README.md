# COMSOL validation: UNO hidden geometry response

## 結論

- 表現力の主張: **確認できた**。COMSOLで3構造すべてに非ゼロの物理応答が生じ、SDF-UNOも3構造を区別して応答した。Dimension-UNOは同一入力なので変化0%。
- 定量精度の主張: **条件付き**。SDF-UNOは電子密度変化の空間方向を捉えたが、変化量とウェハ上profileは全ケースで一致してはいない。

| structure | COMSOL max wafer change | SDF max wafer change | Dimension | full-field ne direction cosine |
|---|---:|---:|---:|---:|
| unequal spacing | 23.40% | 8.81% | 0% | 0.976 |
| individual size | 1.65% | 4.08% | 0% | 0.858 |
| individual height | 4.34% | 7.96% | 0% | 0.986 |

## QA

- COMSOL 6.4, `std2` / Study 2: Optimization.
- 7 common parameters and operating conditions are fixed to `case_g023_op03`.
- Every solved model retained exactly three coil domains in both `geom1_r7_dom` and the Magnetic Fields coil selection.
- Recomputed anchor relative L2 discrepancy from the saved training COMSOL truth was at most 2.685e-06% across ne, ni, Te, and phi.
- The deformed layouts are structural extrapolations. These COMSOL solves validate the specific three points; they do not turn the surrounding SDF space into a guaranteed interpolation range.

## Main files

- `00_comsol_validated_structural_response.svg`: main conference figure.
- `01_wafer_response_magnitude.svg`: direct response-magnitude comparison.
- `02_electron_density_change_maps.svg`: COMSOL/SDF spatial response and residual.
- `03_absolute_field_accuracy.svg`: absolute field errors, including cases where Dimension remains competitive.
- `04_density_response_magnitude.svg`: whole-plasma electron-density response.
- `validation_summary.json`: complete metrics and provenance.
