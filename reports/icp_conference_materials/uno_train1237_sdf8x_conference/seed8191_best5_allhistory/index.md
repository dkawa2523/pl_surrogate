# Seed 8191：5コイル最良解を採用した学会用ケース

探索履歴・候補統計は2–6コイルの全候補を使用し、最終採用解だけを各表現の
5コイル内最良解へ固定したパッケージです。

## 採用した5コイル解

| 表現 | Dmax | 平均Bohm flux | 平均電子密度 |
|---|---:|---:|---:|
| Dimension UNO | 10.082% | 6.248e20 | 3.573e17 m^-3 |
| SDF-UNO 8x | **5.290%** | 4.741e20 | 2.682e17 m^-3 |

## グラフ

- [5コイル採用解のBohm profile](best_bohm_profile_dimension_vs_sdf.png)
- [電子密度profile](best_electron_density_profile_dimension_vs_sdf.png)
- [電子温度profile](best_electron_temperature_profile_dimension_vs_sdf.png)
- [5コイル配置](best_coil_layout_dimension_vs_sdf.png)
- [2–6コイル全探索の収束履歴](optimization_convergence_dimension_vs_sdf.png)
- [2–6コイル別最良値](coil2to6_best_uniformity.png)
- [2–6コイル候補の許容均一性yield](coil2to6_tolerance_yield.png)
- [2–6コイル候補の成功率](coil2to6_success_rate.png)

各図はPNG / PDF / SVGで保存しています。

## 2D空間分布

- [Dimension・SDF・差分の比較](best_2d_fields_dimension_vs_sdf.png)
- [Dimension 5コイル解](best_2d_fields_dimension.png)
- [SDF 5コイル解](best_2d_fields_union_sdf.png)
- [再描画用データ](best_2d_field_data.npz)

表示量は`ne`, `ni`, `Te`, `phi`, Bohm fluxです。

## アニメーション

| 表現 | GIF | 最終フレーム |
|---|---|---|
| Dimension UNO | [300-frame GIF](dimension/dimension_optimization_animation.gif) | [PNG](dimension/dimension_conference_layout.png) |
| SDF-UNO 8x | [300-frame GIF](union_sdf/union_sdf_optimization_animation.gif) | [PNG](union_sdf/union_sdf_conference_layout.png) |

アニメーション途中には2・3・4・5・6コイルの探索候補がすべて含まれます。
最後のフレームのみ、指定した5コイル最良解です。

## 条件

- training checkpoint seed: 1237
- optimizer seed: 8191
- explored coil counts: 2–6
- displayed final design: best candidate at 5 coils
- Dimension global trials: 7,040
- SDF global trials: 56,320
- objective: `r=0–20`, 200 uniform-radius bins, 10 wafer layers
- density threshold: `1e17 m^-3`
- high-fidelity ICP validation: pending
