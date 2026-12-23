# ICP Axisymmetric Dimension–SDF Bohm Optimization Model Case v1

軸対称ICPのDimension表現とFlexible SDF表現について、学習結果、Bohmフラックス最適化、
最適コイル配置、SDF入力をまとめた学会本番用モデルケースです。モデル定義は
[ICP軸対称U-Net・Dimension/SDF表現・Bohm最適化モデルケース](../../../docs/icp_axisymmetric_dimension_sdf_bohm_model_case.md)
を参照してください。

## Bohm最適化パッケージ

### 正式結果：マルチシード best-known 探索

[formal multiseed optimization](formal_multiseed_optimization/index.md)に、正式な集約runから作成した
アニメーション、最終レイアウト、比較図、問題設定図、CSV/NPZ、manifestをまとめています。

| 表現 | seed数 | CMA-ES評価数 | 最良コイル数 | surrogate `Dmax` | 平均密度 |
|---|---:|---:|---:|---:|---:|
| Dimension | 2 | 67,200 | 2 | 13.1716% | `4.8305e17 m^-3` |
| Flexible SDF | 3 | 350,160 | 5 | 5.2810% | `1.9116e17 m^-3` |

- [Dimension正式GIF](formal_multiseed_optimization/dimension/dimension_optimization_animation.gif)
- [Flexible SDF正式GIF](formal_multiseed_optimization/union_sdf/union_sdf_optimization_animation.gif)
- [最良Bohmフラックス偏差分布](formal_multiseed_optimization/best_bohm_profile_dimension_vs_sdf.png)
- [コイル数別結果](formal_multiseed_optimization/coil_count_optimization_comparison.png)
- [最良コイル配置](formal_multiseed_optimization/best_coil_layout_dimension_vs_sdf.png)
- [マルチシード累積収束](formal_multiseed_optimization/optimization_convergence_dimension_vs_sdf.png)
- [正式問題設定](formal_multiseed_optimization/problem_setup/icp_bohm_optimization_problem_setup.png)
- [Bohm目的関数](formal_multiseed_optimization/problem_setup/icp_bohm_objective_definition.png)

この正式版はSDF側にcount-scaled予算を用い、seed数と総評価数もDimension側と異なります。
したがって「各表現で到達したbest-known surrogate候補」の提示に使用し、表現方式だけの公平な効果比較には使用しません。
高忠実度ICP solverによる検証は未実施です。

### 公平比較参照：同一予算探索

[optimization animation v1](optimization_animation_v1/index.md)は、両表現とも33,600 CMA-ES候補、
seed 411、同一探索設定で作成した表現比較用パッケージです。

- [Dimension同一予算GIF](optimization_animation_v1/dimension/dimension_optimization_animation.gif)
- [SDF同一予算GIF](optimization_animation_v1/union_sdf/union_sdf_optimization_animation.gif)
- [同一予算Bohm比較](optimization_animation_v1/best_bohm_profile_dimension_vs_sdf.png)
- [同一予算収束比較](optimization_animation_v1/optimization_convergence_dimension_vs_sdf.png)

この公平比較版のSDF最良候補は2コイル・5.5309%であり、正式版の5コイル・5.2810%とは別候補です。

## 正式な対応関係

| 役割 | run |
|---|---|
| Dimension入力モデル | `icp_stage4_axisymmetric_dimension_v4` |
| SDF入力モデル | `icp_stage4_axisymmetric_neumann_v4` |
| Dimension正式集約 | [icp_stage4_axisymmetric_dimension_r0_20_multiseed_v2](../../../runs/icp_stage4_axisymmetric_dimension_r0_20_multiseed_v2/index.md) |
| Flexible SDF正式集約 | [icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1](../../../runs/icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1/index.md) |
| 正式比較 | [icp_stage4_axisymmetric_dimension_vs_sdf_r0_20_v2](../../../runs/icp_stage4_axisymmetric_dimension_vs_sdf_r0_20_v2/index.md) |

共通の評価契約は、wafer近傍10層、`r=0–20 cm`、200 uniform-radius bins、
平均密度 `>=1e17 m^-3`、feasible候補を厳密な`Dmax`で順位付け、CMA-ES後に
L-BFGS（beta 30 → 60）です。

## Dimension–SDFモデルの学習履歴と電子密度空間分布

[![Dimension–SDFの学習履歴](representation_model_details/dimension_sdf_learning_curves.png)](representation_model_details/dimension_sdf_learning_curves.png)

[![共通bestケースの電子密度Truth・Prediction・Signed error](representation_model_details/dimension_vs_sdf_ne_comparison.png)](representation_model_details/dimension_vs_sdf_ne_comparison.png)

- [図・数値・選択条件の詳細](representation_model_details/index.md)
- 学習履歴: [PNG](representation_model_details/dimension_sdf_learning_curves.png) / [PDF](representation_model_details/dimension_sdf_learning_curves.pdf) / [SVG](representation_model_details/dimension_sdf_learning_curves.svg)
- 電子密度比較: [PNG](representation_model_details/dimension_vs_sdf_ne_comparison.png) / [PDF](representation_model_details/dimension_vs_sdf_ne_comparison.pdf) / [SVG](representation_model_details/dimension_vs_sdf_ne_comparison.svg)

両モデルは同じ359ケース、structure-holdout split、seed、response-scale U-Net、loss、batch size、
120 epochを使用し、構造表現だけを変更しています。SDF側入力は`part_sdf_union + part_source_mean`です。

## 正式SDF最良候補

| 項目 | 値 |
|---|---:|
| representation | `union_sdf` |
| source seed / candidate | `823 / 1` |
| coils | 5 |
| surrogate `Dmax` | 5.2810% |
| mean density | `1.9116e17 m^-3` |
| height span | `2.9957 cm` |
| size span | `0.8908 cm` |

Flexible SDFの再推論と描画では、`coil_size_01`～`coil_size_05`を個別に使用しています。

## 物理パート別SDF

[![正式SDF最良候補の物理パート別SDF](sdf_component_distributions/sdf_best_candidate_physical_part_sdf_distributions.png)](sdf_component_distributions/sdf_best_candidate_physical_part_sdf_distributions.png)

- [PNG](sdf_component_distributions/sdf_best_candidate_physical_part_sdf_distributions.png)
- [PDF](sdf_component_distributions/sdf_best_candidate_physical_part_sdf_distributions.pdf)
- [SVG](sdf_component_distributions/sdf_best_candidate_physical_part_sdf_distributions.svg)
- [metadata](sdf_component_distributions/sdf_best_candidate_physical_part_sdf_distributions_metadata.json)

## 計算領域別SDF

[![正式SDF最良候補の計算領域別SDF](sdf_component_distributions/sdf_best_candidate_computational_region_sdf_distributions.png)](sdf_component_distributions/sdf_best_candidate_computational_region_sdf_distributions.png)

- [PNG](sdf_component_distributions/sdf_best_candidate_computational_region_sdf_distributions.png)
- [PDF](sdf_component_distributions/sdf_best_candidate_computational_region_sdf_distributions.pdf)
- [SVG](sdf_component_distributions/sdf_best_candidate_computational_region_sdf_distributions.svg)
- [metadata](sdf_component_distributions/sdf_best_candidate_computational_region_sdf_distributions_metadata.json)

## SDFモデル入力のコイル和集合

[![正式SDF最良候補のコイル和集合SDF](sdf_component_distributions/sdf_best_candidate_coil_union_model_input_sdf.png)](sdf_component_distributions/sdf_best_candidate_coil_union_model_input_sdf.png)

- [PNG](sdf_component_distributions/sdf_best_candidate_coil_union_model_input_sdf.png)
- [PDF](sdf_component_distributions/sdf_best_candidate_coil_union_model_input_sdf.pdf)
- [SVG](sdf_component_distributions/sdf_best_candidate_coil_union_model_input_sdf.svg)
- [metadata](sdf_component_distributions/sdf_best_candidate_coil_union_model_input_sdf_metadata.json)

個別パート・計算領域SDFは形状説明用の派生図です。実際のケース依存モデル入力は
`part_sdf_union`と非SDFチャネル`part_source_mean`であり、非コイル部品のSDFを追加チャネルとして
入力しているわけではありません。

## 再生成

リポジトリルートから実行します。

```powershell
$env:PLASMA_SURROGATE_ENABLE_TORCH='1'
$env:PYTHONPATH='src'
.\.venv-torch\Scripts\python.exe scripts\build_icp_axisymmetric_bohm_formal_multiseed_conference_v1.py
.\.venv-torch\Scripts\python.exe scripts\build_icp_axisymmetric_bohm_conference_v1.py
.\.venv-torch\Scripts\python.exe experiments\icp_stage4\scripts\plot_icp_axisymmetric_bohm_model_case_v1_sdf_components.py
```

- [正式最適化generator](../../../scripts/build_icp_axisymmetric_bohm_formal_multiseed_conference_v1.py)
- [同一予算比較generator](../../../scripts/build_icp_axisymmetric_bohm_conference_v1.py)
- [SDF図generator](../../../experiments/icp_stage4/scripts/plot_icp_axisymmetric_bohm_model_case_v1_sdf_components.py)
- [モデルケースmanifest](manifest.json)

[ICP学会本番用資料へ戻る](../README.md) / [ICP学会グラフ目次へ戻る](../index.md)
