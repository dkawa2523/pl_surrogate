# Plasma Surrogate レポート一覧

[プロジェクト入口](../README.md)から参照する、生成済みレポートと発表素材の目次です。

| 対象 | 内容 | 入口 |
|---|---|---|
| **ICP学会正式採用資料** | UNO学習結果、SDF説明、Dimension–SDF Bohm最適化の正式入口 | **[正式採用資料総合入口](icp_conference_materials/ADOPTED_MATERIALS.md)** |
| **ICP UNO学習結果** | training seed 1237、Dimension / SDF学習曲線、電子密度の真値・予測・誤差 | **[UNO学習結果正式入口](icp_conference_materials/uno_representation_model_details/index.md)** |
| **ICP Dimension / SDF精度比較** | 4物性平均RMSEの正式主図、NN / NO補助図、説明文・数値表 | **[学会正式採用ガイド](icp_conference_materials/model_family_rmse/ADOPTION_GUIDE.md)** |
| **ICP学会採用版最適化** | seed 8191、コイル一辺1.0以上、採用グラフ・平均0%偏差animation・再現manifest | **[採用版正式入口](icp_conference_materials/adopted_optimization/index.md)** |
| GEC-CCP最終採用図 | RMSE散布図、電子密度空間分布、評価条件、学習loss数式 | [採用結果README](gec_conference_materials/README.md) |
| GEC-CCP学会画像 | 空間分布、真値・予測・誤差、モデル比較、最適化結果、品質図 | [GEC-CCP専用目次](gec_conference_materials/gec_ccp_index.md) |
| GEC-CCP 3モデル詳細 | FFNO・DeepONet・Global MLPの共通testケース空間図と対数学習曲線 | [モデル詳細図](gec_conference_materials/model_detail_assets/index.md) |
| GEC-CCP学習条件数 | 全11モデル、本番val/test固定でtrain 54・48・36・24件を比較 | [全モデル学習条件数アブレーション](../runs/gec_ccp_training_size_ablation_v1/summary_all_models/index.md) |
| GEC-CCP最適化 | 3計測×5 seedsの収束・達成率、費用、TPE profile、最適化後電子密度場 | [最適化グラフ集](gec_conference_materials/optimization_assets/index.md) |
| GEC-CCP / GEC-ICP学会素材 | 両装置の簡略図と独立パーツ | [学会発表用図版](gec_conference_materials/index.md) |
| ICP学会画像 | Axisymmetric Dimension–SDF Bohmモデルケース、SDFパーツ分布、構造最適化 | [ICP学会発表用グラフ](icp_conference_materials/index.md) |
| ICP UNO SDF 8x探索 | 3 seed統合図、2D空間分布、profile、300-frame最適化animation | [SDF 8x学会パッケージ](icp_conference_materials/uno_train1237_sdf8x_conference/index.md) |
| GEC-CCPジオメトリー | 計算領域、境界、メッシュ | [ジオメトリーレポート](gec_ccp_geometry/index.md) |
| GEC-CCPモデル候補 | Model name / Role / Current assessment / application example / referenceの英語表 | [English candidate table](gec_ccp_model_candidates/README.md) / [詳細レポート](gec_ccp_model_candidates/index.md) |
| GEC-ICPジオメトリー | 計算領域、コイル、構造格子 | [ジオメトリーレポート](gec_icp_geometry/index.md) |

学会スライドへ直接配置する場合はPNG、投稿・配布にはPDF、編集にはSVGを使用します。
数値根拠と再生成条件は各素材のmetadata JSONおよび各目次に記載しています。
