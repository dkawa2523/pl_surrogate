# Seed 8191：コイル一辺1.0以上・学会用パッケージ

全コイルの一辺を`1.0–1.44492`に制限したDimension UNO 1倍探索と
SDF-UNO 8倍探索のグラフ・アニメーション一式です。

## 最良結果

| 表現 | コイル数 | Dmax | 平均Bohm flux | 平均密度 |
|---|---:|---:|---:|---:|
| Dimension UNO | 2 | 8.282% | 6.070e20 | 3.465e17 m^-3 |
| SDF-UNO 8x | 3 | **5.118%** | 5.082e20 | 2.888e17 m^-3 |

## 平均0%偏差アニメーション

| 表現 | 300-frame GIF | 最終静止画 |
|---|---|---|
| Dimension UNO | [GIF](dimension/dimension_optimization_animation.gif) | [PNG](dimension/dimension_conference_layout.png) / [PDF](dimension/dimension_conference_layout.pdf) / [SVG](dimension/dimension_conference_layout.svg) |
| SDF-UNO 8x | [GIF](union_sdf/union_sdf_optimization_animation.gif) | [PNG](union_sdf/union_sdf_conference_layout.png) / [PDF](union_sdf/union_sdf_conference_layout.pdf) / [SVG](union_sdf/union_sdf_conference_layout.svg) |

左パネルは各フレームについて
`100 × (Bohm flux / area-weighted mean − 1)`を表示します。面積加重平均を0%とし、
Dimension/SDF共通で縦軸を`−30%～+30%`に固定しています。両GIFは12 fps、
300フレームで、最終フレームを1.8秒保持します。

## 学会用グラフ

- [制約変更前後の全体最良値](size_min1_overall_best.png)
- [制約変更前後のコイル数別比較](size_min1_best_by_coil_count.png)
- [最良Bohm profile](best_bohm_profile_dimension_vs_sdf.png)
- [電子密度profile](best_electron_density_profile_dimension_vs_sdf.png)
- [電子温度profile](best_electron_temperature_profile_dimension_vs_sdf.png)
- [最適コイル配置](best_coil_layout_dimension_vs_sdf.png)
- [探索収束](optimization_convergence_dimension_vs_sdf.png)
- [2–6コイル別最良値](coil2to6_best_uniformity.png)
- [許容均一性yield](coil2to6_tolerance_yield.png)
- [成功率](coil2to6_success_rate.png)

## 2D空間分布

- [Dimension・SDF・差分](best_2d_fields_dimension_vs_sdf.png)
- [Dimension単独](best_2d_fields_dimension.png)
- [SDF単独](best_2d_fields_union_sdf.png)
- [再描画用NPZ](best_2d_field_data.npz)

## 再現用データ

- [Dimension候補](dimension_animation_candidates.csv)
- [SDF候補](union_sdf_animation_candidates.csv)
- [Dimension profile cache](dimension_animation_profiles.npz)
- [SDF profile cache](union_sdf_animation_profiles.npz)
- [数値評価CSV](size_min1_evaluation.csv)
- [manifest](manifest.json)

## 制約・探索条件

- optimizer seed: 8191
- coil counts: 2–6
- coil side bounds: `1.0–1.44492`
- radial objective: `r=0–20`, 200 uniform-radius bins, 10 wafer layers
- density threshold: `1e17 m^-3`
- clearance: `gap >= 0.5 × max(adjacent coil sizes)`
- Dimension: 7,040 global trials
- SDF: 56,320 global trials
- 全CMA・polish候補のサイズ違反: 0件
- high-fidelity ICP validation: pending

静止画はPNG / PDF / SVGで保存しています。
