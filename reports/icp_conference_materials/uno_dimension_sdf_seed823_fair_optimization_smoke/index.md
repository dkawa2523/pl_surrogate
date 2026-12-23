# ICP Axisymmetric Dimension-SDF Bohm Optimization Model Case v1

ICP学会本番用の静止画・アニメーション一式。最新の寸法v4とSDF v4を、同じ密度閾値付きBohm最大局所偏差で比較する。

## アニメーション

| 表現 | GIF | 最終静止画 | 内容 |
|---|---|---|---|
| 寸法 | [GIF](dimension/dimension_optimization_animation.gif) | [PNG](dimension/dimension_conference_layout.png) / [PDF](dimension/dimension_conference_layout.pdf) / [SVG](dimension/dimension_conference_layout.svg) | 左: Bohm 1D、中央: Loss、右: 寸法配置 |
| SDF | [GIF](union_sdf/union_sdf_optimization_animation.gif) | [PNG](union_sdf/union_sdf_conference_layout.png) / [PDF](union_sdf/union_sdf_conference_layout.pdf) / [SVG](union_sdf/union_sdf_conference_layout.svg) | 左: Bohm 1D、中央: Loss、右: SDF生成配置 |

両動画とも全33,600 CMA-ES候補から探索全域を代表する299候補を抽出し、最終フレームはL-BFGS後のベスト候補を1.8秒保持する。Bohm縦軸は両モデルで共通固定である。

## 本番用比較図

- [ベストBohm 1D分布](best_bohm_profile_dimension_vs_sdf.png) / [PDF](best_bohm_profile_dimension_vs_sdf.pdf) / [SVG](best_bohm_profile_dimension_vs_sdf.svg)
- [コイル数別最適化結果](coil_count_optimization_comparison.png) / [PDF](coil_count_optimization_comparison.pdf) / [SVG](coil_count_optimization_comparison.svg)
- [ベストコイル配置](best_coil_layout_dimension_vs_sdf.png) / [PDF](best_coil_layout_dimension_vs_sdf.pdf) / [SVG](best_coil_layout_dimension_vs_sdf.svg)
- [最適化収束](optimization_convergence_dimension_vs_sdf.png) / [PDF](optimization_convergence_dimension_vs_sdf.pdf) / [SVG](optimization_convergence_dimension_vs_sdf.svg)
- [問題設定図](../../bohm_representation_comparison/icp_bohm_optimization_problem_setup.png)
- [Bohm目的関数](../../bohm_representation_comparison/icp_bohm_objective_definition.png)

## サロゲート段階の結果

| 表現 | ベストコイル数 | 最大局所偏差 | 平均密度 [m^-3] |
|---|---:|---:|---:|
| 寸法 | 2 | 13.17% | 3.8698e+17 |
| SDF | 6 | 10.63% | 1.0554e+17 |

SDFの予測最大局所偏差は寸法版より19.3%低い。ただしSDFベストは可変高さを探索上限付近まで使用しており、共通高さ中心の教師分布外である。これはSDFが候補を表現できることを示すが、物理的優位性の確証ではない。ICP再解析前はサロゲート候補として提示する。

## 設定

- checkpoint: `icp_stage4_axisymmetric_dimension_v4` / `icp_stage4_axisymmetric_neumann_v4`
- coil count: 2--6
- optimizer: CMA-ES 4 restart x 35 generation x population 48 + L-BFGS
- wafer band: 10 layers
- radial objective: r=0--20、uniform-radius 200 bins
- density threshold: 1e17 m^-3
- [機械可読manifest](manifest.json)
- [元run](../../../../runs/icp_stage4_axisymmetric_representation_v4_bohm_optimization_v1/index.md)
