# ICP学会正式採用：SDF説明資料

このページを、ICP学会発表で使用するSDF説明図・文章の正式な入口とします。

採用ケースは`ICP-UNO-Bohm-Conference-Adopted-v1`です。図の正本は再生成可能な元ディレクトリを参照しています。

## 推奨説明順序

| 順序 | 目的 | 正式採用図 | 発表時の要点 |
|---:|---|---|---|
| 1 | SDFとは何か | [単一コイルからSDFへの変換](../../axisymmetric_dimension_sdf_bohm_optimization_model_case_v1/sdf_component_distributions/sdf_explainer_uno_model_case.png) | 内部が負、境界が0、外部が正。絶対値は境界までの距離 |
| 2 | SDFを使う理由 | [Dimension–SDF表現範囲](../../axisymmetric_dimension_sdf_bohm_optimization_model_case_v1/sdf_component_distributions/dimension_vs_sdf_geometry_expression_range.png) | Dimensionは定義済みパラメータ族、SDFは空間場としてより広い形状を表現 |
| 3 | UNOへの実入力 | [コイル和集合SDF](../../axisymmetric_dimension_sdf_bohm_optimization_model_case_v1/sdf_component_distributions/sdf_best_candidate_coil_union_model_input_sdf.png) | このケースの幾何入力は個別コイルではなくコイル和集合の`part_sdf_union` |
| 4 | 他部品への適用例 | [非コイル部品別SDF](../../axisymmetric_dimension_sdf_bohm_optimization_model_case_v1/sdf_component_distributions/sdf_best_candidate_noncoil_part_sdf_distributions.png) | 基板、誘電体、窓、プラズマ領域なども同じ考え方でSDF化可能 |
| 5 | 実際の探索制約 | [採用版最適化制約](../icp_uno_adopted_optimization_constraints.png) | SDFの表現能力と、今回の最適化で許可した形状族を区別する |

各図のPDF・SVGはPNGと同じbasenameで保存しています。

## 発表用の短い説明

### SDFとは

SDF（Signed Distance Field）は、各格子点に「最も近い形状境界までの符号付き距離」を格納した空間場です。

- 形状内部：負
- 形状境界：0
- 形状外部：正

形状を画像状の連続分布としてUNOへ入力できるため、位置・間隔・大きさ・高さの変化を空間的な変化として扱えます。

### Dimension入力との違い

Dimension入力は、学習データセット作成時に定義した少数の寸法変数から形状を再構成します。このUNOケースでは、同一サイズ、同一高さ、規則配置の形状族が基本です。

SDF入力は形状そのものを格子場で表すため、そのパラメータ族に含まれない不等間隔配置やサイズ・高さの変化も表現できます。

ただし、表現できることと、学習分布外で高精度に予測できることは同じではありません。学習済みサロゲートの予測信頼性は、引き続き学習データの被覆範囲に依存します。

### この最適化で実際に許可した範囲

今回の採用版SDF探索は完全な自由形状探索ではありません。

- 半径方向：不等間隔
- 高さ：一本の直線に沿う一定傾斜
- コイル辺長：コイル番号に対する線形傾斜
- コイル数：2～6
- 辺長：1.0～1.44492 cm
- 隣接端面間隔：`gap >= 0.5 × max(adjacent coil sizes)`

詳細な幾何・密度・評価領域の条件は[最適化制約の正式記録](../optimization_constraints.md)を参照してください。

## 図の役割に関する注意

- `sdf_explainer_uno_model_case`はSDFの定義を説明する模式図です。
- `dimension_vs_sdf_geometry_expression_range`は表現能力の比較図であり、今回の探索制約をそのまま示す図ではありません。
- 非コイル部品別SDFは説明用の派生場です。今回のUNOモデルに追加チャネルとして入力しているわけではありません。
- 実際のケース依存SDF入力は`part_sdf_union`、対応する非SDFチャネルは`part_source_mean`です。
- 採用最適解はサロゲート予測結果であり、高忠実度ICP再解析前です。

## 再生成

```powershell
$env:PYTHONPATH='src'
.\.venv-torch\Scripts\python.exe experiments\icp_stage4\scripts\plot_icp_axisymmetric_bohm_model_case_v1_sdf_components.py
.\.venv-torch\Scripts\python.exe scripts\plot_icp_adopted_optimization_constraints.py
```

- [SDF図generator](../../../../experiments/icp_stage4/scripts/plot_icp_axisymmetric_bohm_model_case_v1_sdf_components.py)
- [最適化制約図generator](../../../../scripts/plot_icp_adopted_optimization_constraints.py)
- [正式採用版トップへ戻る](../index.md)
