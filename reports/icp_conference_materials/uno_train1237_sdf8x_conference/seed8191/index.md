# Seed 8191：2–6コイル全探索・全体最良ケース

training checkpoint seed 1237、optimizer seed 8191について、コイル数2–6を
すべて探索し、各表現の全体最良解を採用した学会用グラフ一式です。

## 全体最良解

| 表現 | コイル数 | Dmax | 平均Bohm flux | 平均密度 |
|---|---:|---:|---:|---:|
| Dimension UNO | 2 | 8.290% | 5.819e20 | 3.324e17 m^-3 |
| SDF-UNO 8x | 4 | **5.226%** | 5.001e20 | 2.836e17 m^-3 |

## Profile・配置・収束

- [最良Bohm profile](best_bohm_profile_dimension_vs_sdf.png)
- [電子密度profile](best_electron_density_profile_dimension_vs_sdf.png)
- [電子温度profile](best_electron_temperature_profile_dimension_vs_sdf.png)
- [最適コイル配置](best_coil_layout_dimension_vs_sdf.png)
- [2–6コイル全探索の収束履歴](optimization_convergence_dimension_vs_sdf.png)
- [コイル数別最良値](coil_count_optimization_comparison.png)

## 探索性能

- [2–6コイル別最良均一性](coil2to6_best_uniformity.png)
- [許容均一性に対する候補yield](coil2to6_tolerance_yield.png)
- [5%・7.5%・10%以内の成功率](coil2to6_success_rate.png)
- [数値CSV](coil2to6_metrics.csv)

| 許容値 | Dimension | SDF-UNO 8x |
|---|---:|---:|
| 5%以内 | 0% | 0% |
| 7.5%以内 | 0% | 19.55% |
| 10%以内 | 4.33% | 29.12% |

## 2D空間分布

- [Dimension・SDF・差分の5物理量比較](best_2d_fields_dimension_vs_sdf.png)
- [Dimension単独](best_2d_fields_dimension.png)
- [SDF単独](best_2d_fields_union_sdf.png)
- [再描画用NPZ](best_2d_field_data.npz)

表示量は`ne`, `ni`, `Te`, `phi`, Bohm fluxです。

## アニメーション

- [Dimension UNO・300-frame GIF](dimension/dimension_optimization_animation.gif)
- [SDF-UNO 8x・300-frame GIF](union_sdf/union_sdf_optimization_animation.gif)

## 比較条件

- explored coil counts: 2–6
- Dimension global trials: 7,040
- SDF global trials: 56,320
- objective: `r=0–20`, 200 uniform-radius bins, 10 wafer layers
- density threshold: `1e17 m^-3`
- high-fidelity ICP validation: pending

各図はPNG / PDF / SVGで保存しています。
