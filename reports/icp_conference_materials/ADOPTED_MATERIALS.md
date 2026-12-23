# ICP学会正式採用資料

このページを、ICP学会発表で正式採用する図・説明文・数値の最上位入口とします。
後から資料を参照するときは、まずこのページを確認してください。

## 1. UNO学習結果（Dimension / SDF）

**正式入口:** [UNO Dimension / SDF 学習結果](uno_representation_model_details/index.md)

採用する主図は次の2点です。

1. [Dimension / SDF学習曲線](uno_representation_model_details/dimension_sdf_learning_curves.png)
2. [電子密度の真値・予測・符号付き誤差](uno_representation_model_details/dimension_vs_sdf_ne_comparison.png)

発表時の説明、個別図、PDF・SVG、数値CSV、再現metadataは、上記の正式入口にまとめています。
学習checkpointはUNOのtraining seed 1237です。

## 2. SDFの説明

**正式入口:** [SDF説明図・文章](adopted_optimization/sdf_explanation/index.md)

SDFの定義、Dimensionとの表現範囲、部品別SDF、実際のモデル入力、最適化制約を説明します。

## 3. NN系 / NO系モデルのRMSE比較

**正式入口:** [Dimension / SDF モデルファミリー別RMSE](model_family_rmse/index.md)

主図には、**[4物性平均RMSEのシンプルなDimension / SDF比較](model_family_rmse/dimension_vs_sdf_relative_rmse_comparison.png)**
を使用します。発表用の説明文と数値表は
**[学会正式採用ガイド](model_family_rmse/ADOPTION_GUIDE.md)**を参照してください。
GEC-CCP形式の物性別散布図は補助図として同じ正式入口に整理しています。
FNOは正式図から除外しています。

## 4. UNO Bohm最適化結果

**正式入口:** [UNO Dimension–SDF Bohm最適化](adopted_optimization/index.md)

採用ケース、Bohm profile、コイル配置、探索収束、2D場、animation、数値CSV、再現manifestをまとめています。

## 正式採用資料の使い分け

| 発表内容 | 参照先 |
|---|---|
| UNOがどのように学習されたか | [UNO学習結果](uno_representation_model_details/index.md) |
| Dimension入力とSDF入力の予測精度 | [電子密度比較図](uno_representation_model_details/dimension_vs_sdf_ne_comparison.png) |
| SDFとは何か | [SDF説明資料](adopted_optimization/sdf_explanation/index.md) |
| NN系とNO系の物性別RMSE | [モデルファミリー別RMSE](model_family_rmse/index.md) |
| DimensionとSDFの総合精度を簡潔に比較 | [正式採用主図](model_family_rmse/dimension_vs_sdf_relative_rmse_comparison.png) |
| SDFを使った構造探索の結果 | [最適化正式採用版](adopted_optimization/index.md) |

PNGはスライド、PDFは原稿・印刷、SVGは編集に使用します。数値を引用するときは、
各正式入口からリンクされたCSVとmetadataを根拠としてください。
