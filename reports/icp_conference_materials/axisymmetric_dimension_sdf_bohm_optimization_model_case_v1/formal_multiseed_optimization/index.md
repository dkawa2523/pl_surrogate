# ICP Axisymmetric Dimension-SDF Bohm Optimization Model Case v1: Formal Multiseed Optimization

ICP学会本番用の正式なbest-known最適化パッケージです。Dimensionは2 seed・
67,200 CMA-ES評価、Flexible SDFは3 seed・count-scaled
350,160 CMA-ES評価を集約しています。探索予算が異なるため、
これは各表現で到達した最良候補の提示であり、表現方式だけの公平な効果比較ではありません。
同一予算の比較には[33,600評価/表現の公平比較](../optimization_animation_v1/index.md)を使用してください。

## 学会用アニメーション

| 表現 | GIF | 最終フレーム静止画 | フレーム |
|---|---|---|---:|
| Dimension | [GIF](dimension/dimension_optimization_animation.gif) | [PNG](dimension/dimension_conference_layout.png) / [PDF](dimension/dimension_conference_layout.pdf) / [SVG](dimension/dimension_conference_layout.svg) | 300 |
| Flexible SDF | [GIF](union_sdf/union_sdf_optimization_animation.gif) | [PNG](union_sdf/union_sdf_conference_layout.png) / [PDF](union_sdf/union_sdf_conference_layout.pdf) / [SVG](union_sdf/union_sdf_conference_layout.svg) | 300 |

各GIFはseedを集約順に連結したCMA-ES履歴から、探索範囲を代表する候補、累積最良値の更新点、
各source境界、L-BFGSに渡した候補を保持して抽出し、最終フレームに集約後のL-BFGS最良解を表示します。
最終フレームは1.8秒保持します。

## 比較図

- [最良Bohmフラックス偏差分布](best_bohm_profile_dimension_vs_sdf.png) / [PDF](best_bohm_profile_dimension_vs_sdf.pdf) / [SVG](best_bohm_profile_dimension_vs_sdf.svg)
- [コイル数別の最適化結果](coil_count_optimization_comparison.png) / [PDF](coil_count_optimization_comparison.pdf) / [SVG](coil_count_optimization_comparison.svg)
- [最良コイル配置](best_coil_layout_dimension_vs_sdf.png) / [PDF](best_coil_layout_dimension_vs_sdf.pdf) / [SVG](best_coil_layout_dimension_vs_sdf.svg)
- [マルチシード累積収束](optimization_convergence_dimension_vs_sdf.png) / [PDF](optimization_convergence_dimension_vs_sdf.pdf) / [SVG](optimization_convergence_dimension_vs_sdf.svg)
- [正式問題設定](problem_setup/icp_bohm_optimization_problem_setup.png) / [PDF](problem_setup/icp_bohm_optimization_problem_setup.pdf) / [SVG](problem_setup/icp_bohm_optimization_problem_setup.svg)
- [Bohm目的関数定義](problem_setup/icp_bohm_objective_definition.png) / [PDF](problem_setup/icp_bohm_objective_definition.pdf) / [SVG](problem_setup/icp_bohm_objective_definition.svg)

## 正式なsurrogate最良結果

| 表現 | seed | コイル数 | 最大局所偏差 | 平均密度 [m^-3] | CMA-ES評価数 |
|---|---:|---:|---:|---:|---:|
| Dimension | 823 | 2 | 13.1716% | 4.830511e+17 | 67,200 |
| Flexible SDF | 823 | 5 | 5.2810% | 1.911589e+17 | 350,160 |

formal best-known候補ではFlexible SDFの最大局所偏差がDimensionより59.91%低下しています。
ただしこの差には、SDF側の可変設計次元、count-scaled探索予算、seed数の差も含まれます。

## 目的関数と検証状態

- wafer近傍10 axial layers、`r=0--20 cm`、200 uniform-radius bins
- `Dmax = max |local area-weighted Bohm flux / global area-weighted mean - 1|`
- 平均密度制約: `>= 1e17 m^-3`
- CMA-ES multiseed探索後にL-BFGS（beta 30 -> 60）でpolish
- Flexible SDFの推論と描画には`coil_size_01...05`を個別に使用
- ここに示す値はsurrogate予測。高忠実度ICP solverによる検証は未実施

## 再現情報

- [機械可読manifest](manifest.json)
- [Dimension抽出候補](dimension_animation_candidates.csv) / [再推論profile](dimension_animation_profiles.npz)
- [Flexible SDF抽出候補](union_sdf_animation_candidates.csv) / [再推論profile](union_sdf_animation_profiles.npz)
- [正式Dimension集約run](../../../../runs/icp_stage4_axisymmetric_dimension_r0_20_multiseed_v2/index.md)
- [正式Flexible SDF集約run](../../../../runs/icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1/index.md)
- [正式比較run](../../../../runs/icp_stage4_axisymmetric_dimension_vs_sdf_r0_20_v2/index.md)
- generator: [`scripts/build_icp_axisymmetric_bohm_formal_multiseed_conference_v1.py`](../../../../scripts/build_icp_axisymmetric_bohm_formal_multiseed_conference_v1.py)
