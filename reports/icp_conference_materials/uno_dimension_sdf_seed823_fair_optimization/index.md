# ICP学会用 UNO 寸法–SDF最適化（seed 823）

同一大域Trial数で実行したUNO寸法表現とSDF表現のBohm flux均一化結果を、静止画とアニメーションにまとめた。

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
| 寸法UNO | 2 | 13.174% | 6.872e20 | 3.870e17 |
| SDF–UNO | 6 | 10.627% | 1.874e20 | 1.055e17 |

SDFの`Dmax`は寸法表現より19.33%低い。ただしSDF最良候補の平均密度は制約下限直上であり、同一処理量における優位性を意味しない。全結果はサロゲート予測であり、高忠実度ICP検証は未実施である。

## アニメーション

| 表現 | GIF | 最終フレーム |
|---|---|---|
| 寸法UNO | [optimization animation](dimension/dimension_optimization_animation.gif) | [PNG](dimension/dimension_conference_layout.png) / [PDF](dimension/dimension_conference_layout.pdf) / [SVG](dimension/dimension_conference_layout.svg) |
| SDF–UNO | [optimization animation](union_sdf/union_sdf_optimization_animation.gif) | [PNG](union_sdf/union_sdf_conference_layout.png) / [PDF](union_sdf/union_sdf_conference_layout.pdf) / [SVG](union_sdf/union_sdf_conference_layout.svg) |

各動画は300 frame、12 fpsで、次を同期表示する。

1. wafer-near Bohm flux profile
2. 実行可能候補のrunning-best `Dmax`
3. chamber、wafer、評価帯、コイル配置

最終frameはL-BFGS後の最良候補である。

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
- source run: `runs/icp_axisymmetric_operator_case_v1/optimization_fair_uno_dimension_vs_sdf_seed823`
