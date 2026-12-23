# ICP学会用 UNO 半サイズ間隔制約付き最適化（seed 823）

隣接コイルの半径方向端面間隔に、次のhard constraintを適用したUNO寸法–SDF最適化結果。

\[
g_i \ge 0.5\max(s_i,s_{i+1})
\]

## 比較条件

- optimizer seed: 823
- coil count: 2–6
- global trials: 7,040 / representation
- per coil count: Sobol 128 + BIPOP-CMA 1,280
- local polish: L-BFGS、各コイル数上位6候補
- objective: wafer-near maximum relative Bohm-flux deviation `Dmax`
- objective domain: `r=0–20`、200 uniform-radius bins、10 wafer layers
- density constraint: mean density `>=1e17 m^-3`
- dimension: 等間隔、同一高さ、同一サイズ
- SDF: 不等間隔、高さ傾斜、サイズ傾斜

## 最適化結果

| 表現 | 最適コイル数 | Dmax | 平均Bohm flux | 平均密度 |
|---|---:|---:|---:|---:|
| 寸法UNO | 2 | 13.193% | 6.837e20 | 3.853e17 |
| SDF–UNO | 6 | 12.518% | 2.969e20 | 1.660e17 |

新制約下でもSDFの`Dmax`は寸法表現より約5.12%低い。制約なしSDFの10.627%からは悪化したが、平均fluxと平均密度は増加した。全結果はサロゲート予測であり、高忠実度ICP検証は未実施である。

## アニメーション

| 表現 | GIF | 最終フレーム |
|---|---|---|
| 寸法UNO | [optimization animation](dimension/dimension_optimization_animation.gif) | [PNG](dimension/dimension_conference_layout.png) / [PDF](dimension/dimension_conference_layout.pdf) / [SVG](dimension/dimension_conference_layout.svg) |
| SDF–UNO | [optimization animation](union_sdf/union_sdf_optimization_animation.gif) | [PNG](union_sdf/union_sdf_conference_layout.png) / [PDF](union_sdf/union_sdf_conference_layout.pdf) / [SVG](union_sdf/union_sdf_conference_layout.svg) |

各動画は300 frame、12 fps。wafer-near Bohm flux、running-best `Dmax`、コイル配置を同期表示する。

## 比較静止画

- [最良Bohm profile](best_bohm_profile_dimension_vs_sdf.png) / [PDF](best_bohm_profile_dimension_vs_sdf.pdf) / [SVG](best_bohm_profile_dimension_vs_sdf.svg)
- [コイル数別最適値](coil_count_optimization_comparison.png) / [PDF](coil_count_optimization_comparison.pdf) / [SVG](coil_count_optimization_comparison.svg)
- [最良コイル配置](best_coil_layout_dimension_vs_sdf.png) / [PDF](best_coil_layout_dimension_vs_sdf.pdf) / [SVG](best_coil_layout_dimension_vs_sdf.svg)
- [最適化収束履歴](optimization_convergence_dimension_vs_sdf.png) / [PDF](optimization_convergence_dimension_vs_sdf.pdf) / [SVG](optimization_convergence_dimension_vs_sdf.svg)

## 再現用データ

- [manifest](manifest.json)
- [寸法アニメーション候補](dimension_animation_candidates.csv)
- [SDFアニメーション候補](union_sdf_animation_candidates.csv)
- [寸法profile cache](dimension_animation_profiles.npz)
- [SDF profile cache](union_sdf_animation_profiles.npz)
- source run: `runs/icp_axisymmetric_operator_case_v1/optimization_fair_uno_dimension_vs_sdf_seed823_halfsize_gap`
