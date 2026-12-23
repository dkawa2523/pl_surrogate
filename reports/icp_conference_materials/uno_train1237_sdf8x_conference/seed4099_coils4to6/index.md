# Seed 4099：4–6コイル限定 SDF 8x学会用ケース

training checkpoint seed 1237、optimizer seed 4099について、探索履歴と評価対象を
4–6コイルへ限定したDimension UNO対SDF-UNO 8xの学会用パッケージです。

## 主要結果

| 表現 | 4–6コイル内の最良 | コイル数 | 7.5%以内の発見率 | 10%以内の発見率 |
|---|---:|---:|---:|---:|
| Dimension UNO | 8.665% | 4 | 0 / 4,224 = 0% | 25 / 4,224 = 0.592% |
| SDF-UNO 8x | **5.090%** | 4 | 6,749 / 33,792 = **19.97%** | 9,730 / 33,792 = **28.79%** |

5%以内は両表現とも0件ですが、SDFは5%近傍へ到達し、7.5%・10%以内の
候補をDimensionより高い率で発見しています。

## 発表用グラフ

- [4–6コイルの最良均一性](coil4to6_best_uniformity.png)
- [許容均一性に対する候補yield](coil4to6_tolerance_yield.png)
- [5%・7.5%・10%以内の成功率](coil4to6_success_rate.png)
- [最良Bohm profile](best_bohm_profile_dimension_vs_sdf.png)
- [電子密度profile](best_electron_density_profile_dimension_vs_sdf.png)
- [電子温度profile](best_electron_temperature_profile_dimension_vs_sdf.png)
- [コイル配置](best_coil_layout_dimension_vs_sdf.png)
- [探索収束](optimization_convergence_dimension_vs_sdf.png)
- [4–6コイル別比較](coil_count_optimization_comparison.png)

各図はPNG / PDF / SVGで保存しています。

## 2次元空間分布

- [Dimension・SDF・差分の5物理量比較](best_2d_fields_dimension_vs_sdf.png)
- [Dimension単独](best_2d_fields_dimension.png)
- [SDF単独](best_2d_fields_union_sdf.png)
- [再描画用NPZ](best_2d_field_data.npz)

比較対象は`ne`, `ni`, `Te`, `phi`, Bohm fluxです。左右の表現には共通color scaleを
用い、右列にSDF－Dimension差分を示しています。

## 4–6コイル限定アニメーション

| 表現 | 300-frame GIF | 最終フレーム |
|---|---|---|
| Dimension UNO | [GIF](dimension/dimension_optimization_animation.gif) | [PNG](dimension/dimension_conference_layout.png) |
| SDF-UNO 8x | [GIF](union_sdf/union_sdf_optimization_animation.gif) | [PNG](union_sdf/union_sdf_conference_layout.png) |

両GIFとも12 fps、300フレームです。アニメーション候補から2・3コイルを除外し、
4–6コイルの探索進行だけを表示しています。

## 条件

- coil count: 4–6のみを表示・集計
- Dimension global trials: 4,224
- SDF 8x global trials: 33,792
- objective: `r=0–20`, 200 uniform-radius bins, 10 wafer layers
- density constraint: mean density `>= 1e17 m^-3`
- clearance: `gap >= 0.5 × max(adjacent coil sizes)`
- high-fidelity ICP validation: pending

SDFとDimensionでは探索予算が8倍異なります。したがって候補の絶対数ではなく、
成功率、到達最良値、コイル数別傾向を併記しています。
