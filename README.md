# Plasma Surrogate project portal

## 新パッケージ pl-field

[導入と最初の予測](fieldkit/README.md)・[部品と2電源の同時設計](fieldkit/examples/thermal.md)・[物理式の設定](fieldkit/physics.md)・[実装範囲と確認結果](docs/surrogate_platform_design.md#delivery)

**学習・評価・解析は[リポジトリ外の案件フォルダ](fieldkit/README.md#案件フォルダから使う)で行います。** 同梱例の使い方と、案件を開いたエージェントへの依頼例も掲載しています。基盤を改良する場合は [AGENTS.md](AGENTS.md) と[担当範囲と拡張](fieldkit/README.md#担当範囲と拡張)を参照してください。

ソースからの初回導入は、専用の仮想環境を有効にしてこのリポジトリのルートで `python -m pip install ./fieldkit` を実行します。下記の過去の学習ランは不要です。

[モデル比較](fieldkit/models.md)・[保存場の断面・積分・再採点](fieldkit/observations.md)・[ClearML を使う場合の別パッケージ](integrations/clearml/README.md)

本体だけで特徴化、訓練、保留評価、推論、設計探索、外部計算との照合が完結します。チームで資産を共有する環境では `python -m pip install ./fieldkit ./integrations/clearml` で任意の連携を導入できます。

自分のデータから始める場合は [入力の選び方](fieldkit/README.md#自分のデータへ置換する)、保存モデルがある場合は [単件・一括の推論](fieldkit/README.md#最初の予測)、物理場がある場合は [モデルを使わない観測](fieldkit/observations.md) を参照してください。

## 従来版の再現と 2026-12-23 の学習データ・結果

このブランチは、今回使ったGEC・ICPの学習用データ、分割、保存重み、予測、評価、設計探索結果を含みます。
取得には Git LFS を使用してください。クローン後に `git lfs pull` を実行すると大容量ファイルを取得できます。

- [学習用データ](data/)と[ICPの教師・評価用ビュー](runs/foundation_teacher_preparation_20261123/)
- [GEC全候補の集計](runs/rebuild_20261221/production/gec_selection/summary/report.md)と[検証選定後の図](runs/rebuild_20261221/production/gec_selection/publication/index.md)
- [学会条件の再評価](runs/rebuild_20261221/production/foundation/conference_fixed/verification/)と[ICPの本学習](runs/rebuild_20261221/production/foundation/icp_retry/)
- [ICPの比較表](runs/rebuild_20261221/production/icp/comparison.csv)、[最適化の検算値](runs/rebuild_20261221/production/icp/checked_optima.csv)、[U-Net比較](runs/rebuild_20261221/production/icp/unet/comparison/index.md)

保存時の絶対パスを含む索引・設定があります。別の場所で再実行するときは、元記録を保持し、作業用コピーの参照先を移して新しい出力先を指定してください。
過去の全試行や変換前の生データの複製は収録対象外です。精度の未達項目と外部計算が必要な範囲は[基盤レビュー](docs/foundation_review.md)を参照してください。

従来版の YAML、保存モデルや比較の再現には [従来版の手順](README_mainline.md) と対応する旧ソース・環境が必要です。これらの設定や重みを直接 `pl-field` に渡すことはできません。
[基盤の目的と責務](docs/00_product_foundation_policy.md)と
[基盤の確認記録](docs/foundation_review.md)に、現在の提供範囲と確認結果を示します。

現行ICP U-Netの正式な目的・構造入力・学習・評価契約は
[ICP正式版U-Net仕様](README_ICP.md)を参照してください。

学会発表に採用したGEC-CCPのRMSE散布図、電子密度空間分布、評価条件、loss数式は、
[GEC-CCP学会発表用・採用結果README](reports/gec_conference_materials/README.md)から直接参照できます。
補助的な学習曲線とモデル別詳細図は[GEC-CCPモデル詳細図](reports/gec_conference_materials/model_detail_assets/index.md)にあります。

全11モデルのtrain 54→48／36／24件アブレーションは、[GEC-CCP全モデル学習条件数評価](runs/gec_ccp_training_size_ablation_v1/summary_all_models/index.md)にあります。元の3モデルだけの要約は[こちら](runs/gec_ccp_training_size_ablation_v1/summary/index.md)です。

実装・ベンチマーク・発表資料へプロジェクト直下から移動するための入口です。
製品コードの概要と利用方法は[メインREADME](README_mainline.md)、GEC-CCPの再学習手順は
[Benchmark runbook](Benchmarkrun.md)を参照してください。

## GEC-CCP学会用画像

[GEC-CCP学会用画像の専用目次](reports/gec_conference_materials/gec_ccp_index.md)に、
次の素材をまとめています。

- ジオメトリーとCOMSOLメッシュ
- 電子密度、イオン密度、電子温度、電位の2D空間分布と平面斜視図
- モデル別の真値・予測値・空間誤差分布
- モデル精度、物性別R²、データセット品質、前処理の図
- センサー同化・入力最適化の収束、達成率、費用、TPE profile、最適化後電子密度場
- PNG、PDF、SVG、metadataと再生成スクリプト

全レポートの入口は[reports/index.md](reports/index.md)、GEC-CCP / GEC-ICPを含む
学会素材全体は[学会発表用図版](reports/gec_conference_materials/index.md)です。

## ICP学会用画像

[ICP学会用画像の専用目次](reports/icp_conference_materials/index.md)に、FFNOサロゲートを
用いたコイル構造最適化の結果をまとめています。コイル配置の最適化前後、240 trialの
最適化履歴、電子・イオン密度場、主要QoIをPNG・PDF・SVGで参照できます。

この結果は学習済みサロゲート内の探索結果です。最適構造の物理的な採用判断には、別途
高忠実度シミュレーションによる再検証が必要です。

## 開発ドキュメント

- [アーキテクチャ](docs/01_architecture.md)
- [データ契約](docs/02_data_contract.md)
- [前処理と特徴量](docs/03_preprocess_and_features.md)
- [学習モデル](docs/04_training_models.md)
- [推論と評価](docs/05_inference_and_evaluation.md)
- [拡張ガイド](docs/07_extension_guide.md)
- [ICP SDF構造最適化用operator学習の再現仕様](docs/icp_sdf_operator_training_for_structure_optimization.md)
