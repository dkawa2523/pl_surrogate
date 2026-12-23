# GEC-CCP 学会用画像・専用目次

最終採用したRMSE散布図、電子密度空間分布、評価条件、学習lossの数式は
[GEC-CCP学会発表用・採用結果README](README.md)を参照してください。

FFNO・DeepONet・Global MLPの共通testケース空間分布と対数学習曲線は、[3モデルの学会用詳細図](model_detail_assets/index.md)にまとめています。

FFNO 3-seed ensembleを固定13 Testケースで評価した
[不確実性較正・独立物理検証](uncertainty_physics_validation/index.md)では、
予測区間の被覆率、誤差–seed spread相関、準中性、Poisson残差、正値性、積分量を確認できます。

[プロジェクト入口](../../README.md) → [レポート一覧](../index.md) → GEC-CCP学会用画像

GEC-CCPの発表用画像は、主に[`independent_assets/`](independent_assets/index.md)に
集約しています。このページはGEC-ICP素材と混在せず、GEC-CCPだけを目的別に選ぶための
入口です。画像の正本は移動・複製せず、PNG、PDF、SVG、metadataを同じbasenameで管理します。

## 最初に使う図

| 発表内容 | 推奨図 |
|---|---|
| 装置と計算領域 | [ジオメトリー SVG](independent_assets/ccp_geometry_conference.svg) |
| 代表的なプラズマ分布 | [電子密度2D SVG](independent_assets/ccp_electron_density_2d.svg) |
| データセットの応答範囲 | [応答多様性 SVG](independent_assets/ccp_dataset_response_coverage.svg) |
| モデルの値精度と空間形状精度 | [全モデル散布図 SVG](independent_assets/ccp_model_accuracy_scatter.svg) |
| 物性別のモデル精度 | [電子密度–電子温度 R²](independent_assets/ccp_model_r2_ne_vs_te.svg) / [イオン密度–電位 R²](independent_assets/ccp_model_r2_ni_vs_phi.svg) |
| 目的変数前処理と3-seed再現性 | [15条件の総合比較](target_preprocessing_ablation_v1/00_conference_summary.svg) / [物理量別比較](target_preprocessing_ablation_v1/01_physical_field_error_heatmap.svg) / [3-seed確認](target_preprocessing_ablation_v1/05_three_seed_confirmation.svg) |
| Linear密度の規格化・下限値 | [規格化と物理指標の総合比較](linear_density_scaling_ablation_v1/00_decision_summary.svg) / [規格化方式](linear_density_scaling_ablation_v1/01_affine_scaler_comparison.svg) / [密度打ち切り](linear_density_scaling_ablation_v1/02_lower_cutoff_tradeoff.svg) |
| センサー同化・入力最適化 | [疑似PAP問題設定・500 trialアニメーション](optimization_assets/pap_inverse_example/index.md) / [multi-seed達成率](optimization_assets/ccp_opt_multiseed_attainment_rate.png) / [TPE trial profile](optimization_assets/ccp_opt_tpe_trial_profiles_all_measurements.png) |

## 4物性の空間分布

通常2D図は定量説明、平面斜視図は表紙・概要向けです。密度は対数色、電子温度と電位は
線形色で表示しています。

| 物理量 | 通常2D | 平面斜視 |
|---|---|---|
| 電子密度 $n_e$ | [PNG](independent_assets/ccp_electron_density_2d.png) / [PDF](independent_assets/ccp_electron_density_2d.pdf) / [SVG](independent_assets/ccp_electron_density_2d.svg) / [metadata](independent_assets/ccp_electron_density_2d_metadata.json) | [PNG](independent_assets/ccp_electron_density_perspective.png) / [PDF](independent_assets/ccp_electron_density_perspective.pdf) / [SVG](independent_assets/ccp_electron_density_perspective.svg) / [metadata](independent_assets/ccp_electron_density_perspective_metadata.json) |
| イオン密度 $n_i$ | [PNG](independent_assets/ccp_ion_density_2d.png) / [PDF](independent_assets/ccp_ion_density_2d.pdf) / [SVG](independent_assets/ccp_ion_density_2d.svg) / [metadata](independent_assets/ccp_ion_density_2d_metadata.json) | [PNG](independent_assets/ccp_ion_density_perspective.png) / [PDF](independent_assets/ccp_ion_density_perspective.pdf) / [SVG](independent_assets/ccp_ion_density_perspective.svg) / [metadata](independent_assets/ccp_ion_density_perspective_metadata.json) |
| 電子温度 $T_e$ | [PNG](independent_assets/ccp_electron_temperature_2d.png) / [PDF](independent_assets/ccp_electron_temperature_2d.pdf) / [SVG](independent_assets/ccp_electron_temperature_2d.svg) / [metadata](independent_assets/ccp_electron_temperature_2d_metadata.json) | [PNG](independent_assets/ccp_electron_temperature_perspective.png) / [PDF](independent_assets/ccp_electron_temperature_perspective.pdf) / [SVG](independent_assets/ccp_electron_temperature_perspective.svg) / [metadata](independent_assets/ccp_electron_temperature_perspective_metadata.json) |
| 電位 $\phi$ | [PNG](independent_assets/ccp_electric_potential_2d.png) / [PDF](independent_assets/ccp_electric_potential_2d.pdf) / [SVG](independent_assets/ccp_electric_potential_2d.svg) / [metadata](independent_assets/ccp_electric_potential_2d_metadata.json) | [PNG](independent_assets/ccp_electric_potential_perspective.png) / [PDF](independent_assets/ccp_electric_potential_perspective.pdf) / [SVG](independent_assets/ccp_electric_potential_perspective.svg) / [metadata](independent_assets/ccp_electric_potential_perspective_metadata.json) |

## 学習モデル別の真値・予測値・空間誤差

学会用の要約散布図だけでなく、各モデル・各物性の空間分布を確認する詳細評価です。

| 対象 | 内容 | 詳細ページ |
|---|---|---|
| 共通比較モデル | Validation-onlyで選択したモデルのTruth / Prediction / Errorと全テスト集約 | [NN / Neural Operator比較](../../runs/gec_ccp_nn_operator_comparison_v1/evaluation/spatial_truth_pred_error/index.md) |
| 採用POD-DeepONet | branch調整後モデルのTruth / Prediction / Error | [POD branch tuned v2](../../runs/gec_ccp_pod_branch_tuned_v2/evaluation/spatial_truth_pred_error/index.md) |
| 単発追加モデル | DeepONet plasma、CNO、U-Net++の追加評価 | [single-run additions](../../runs/gec_ccp_nn_operator_comparison_v2_single_run_additions/evaluation/spatial_truth_pred_error/index.md) |

これらの詳細図はモデルごとに代表ケースが異なる場合があります。モデル間を同じ座標上で
比較するときは、次節の共通テスト集約図とCSVを併用してください。

## 学習データ数の比較

学習条件数54・48・36・24に対する全モデルの誤差と、共通Mediumテストケースにおける
FFNO／POD-DeepONet／DenseMLPの54条件Truth・Prediction・Error、およびFFNO／DenseMLPの
学習データ数別電子密度空間誤差をまとめています。

- [学会用グラフ一式](training_size_ablation/index.md)
- 全体指標: case-macro relative RMSE／case-macro relative gradient error
- 物性別指標: [電子密度–電子温度RMSE](training_size_ablation/ccp_n54_relative_rmse_ne_vs_te.svg) / [電位–イオン密度RMSE](training_size_ablation/ccp_n54_relative_rmse_phi_vs_ni.svg)
- 空間分布: [54条件3モデルの真値・予測値・誤差](training_size_ablation/ccp_n54_ffno_pod_deeponet_densemlp_ne_comparison.svg)
- 学習数比較: 真値、54条件モデルの符号付き誤差、24条件モデルの符号付き誤差

## モデル比較

| 図 | ファイル |
|---|---|
| 値誤差–空間勾配誤差 | [PNG](independent_assets/ccp_model_accuracy_scatter.png) / [PDF](independent_assets/ccp_model_accuracy_scatter.pdf) / [SVG](independent_assets/ccp_model_accuracy_scatter.svg) |
| 高精度領域拡大 | [PNG](independent_assets/ccp_model_accuracy_scatter_zoom.png) / [PDF](independent_assets/ccp_model_accuracy_scatter_zoom.pdf) / [SVG](independent_assets/ccp_model_accuracy_scatter_zoom.svg) |
| 4物性別の精度 | [PNG](independent_assets/ccp_model_accuracy_by_field.png) / [PDF](independent_assets/ccp_model_accuracy_by_field.pdf) / [SVG](independent_assets/ccp_model_accuracy_by_field.svg) |
| 電子密度–電子温度 R² | [PNG](independent_assets/ccp_model_r2_ne_vs_te.png) / [PDF](independent_assets/ccp_model_r2_ne_vs_te.pdf) / [SVG](independent_assets/ccp_model_r2_ne_vs_te.svg) |
| イオン密度–電位 R² | [PNG](independent_assets/ccp_model_r2_ni_vs_phi.png) / [PDF](independent_assets/ccp_model_r2_ni_vs_phi.pdf) / [SVG](independent_assets/ccp_model_r2_ni_vs_phi.svg) |

数値は[総合・物性別CSV](independent_assets/ccp_model_accuracy_scatter_data.csv)と
[R² CSV](independent_assets/ccp_model_r2_scatter_data.csv)にあります。モデルの特徴と参考文献は
[独立パーツ集のモデル表](independent_assets/index.md#比較対象モデルと位置づけ)を参照してください。

## 目的変数前処理の比較

固定した54/11/13のTrain/Validation/Test分割で、目的変数前処理だけを5通りに変更し、
FFNO、POD-DeepONet、DenseMLPを比較しました。checkpointはValidationのみで選び、評価は
inverse transform後の物理単位・ケース中央値相対L2誤差で統一しています。

- [結果一式と図の読み方](target_preprocessing_ablation_v1/index.md)
- [変換前後の学習分布](target_preprocessing_ablation_v1/target_distribution_transform_effect.svg)
- [物理量別誤差ヒートマップ](target_preprocessing_ablation_v1/01_physical_field_error_heatmap.svg)
- [空間勾配・正値性の独立確認](target_preprocessing_ablation_v1/04_gradient_and_positivity_checks.svg)
- [選択候補の3-seed確認](target_preprocessing_ablation_v1/seed_confirmation.md)

3-seedの総合誤差比（候補前処理÷線形）は、FFNOのTe logが94.5±3.7%、
POD-DeepONetのTe logが96.0±12.4%、DenseMLPのphysics hybridが186.0±70.0%でした。
分布の歪度低下だけでは精度改善を保証せず、モデルと物理量の組合せで判断する必要があります。

### Linear密度の規格化と下限値

ne/niの物理変換をlinearに固定したまま、plasma領域z-score、robust、min-max、
外部ゼロを含むz-scoreを比較しました。さらに下限なし、$10^{12}$、$10^{13}$、
$10^{14}$ m$^{-3}$を比較し、元の未打ち切りtest真値に対して評価しています。

- [結論・定義・数値表](linear_density_scaling_ablation_v1/index.md)
- [論文用の物理検証ロジック・数式・一次文献](linear_density_scaling_ablation_v1/paper_validation/paper_validation_report.md)
- [scalerが暗黙のloss重みを変える機構](linear_density_scaling_ablation_v1/paper_validation/03_scaling_mechanism.svg)
- [同一testケースの対比較とbootstrap 95%区間](linear_density_scaling_ablation_v1/paper_validation/04_paired_physical_effects.svg)
- [密度floorが作る不可避な物理歪み](linear_density_scaling_ablation_v1/paper_validation/05_cutoff_physical_validity.svg)
- [robust scalingの3-seed再現性](linear_density_scaling_ablation_v1/paper_validation/06_multiseed_robust_confirmation.svg)
- [scalerによる学習loss balance](linear_density_scaling_ablation_v1/paper_validation/07_training_loss_conditioning.svg)
- [全域・境界・空間電荷の絶対誤差](linear_density_scaling_ablation_v1/00_decision_summary.svg)
- [plasma z-scoreを100%とした規格化比較](linear_density_scaling_ablation_v1/01_affine_scaler_comparison.svg)
- [低密度精度と不可避な物理歪み](linear_density_scaling_ablation_v1/02_lower_cutoff_tradeoff.svg)

共通既定値はplasma領域z-score・打ち切りなしです。robustはFFNOとDenseMLPで改善しましたが
POD-DeepONetでは悪化し、モデル別候補に留まります。$10^{12}$ m$^{-3}$は正値保証が必要な場合の
安全側下限、$10^{14}$ m$^{-3}$は境界と空間電荷を明確に壊すため棄却します。

## その他のGEC-CCP素材

| 分類 | ファイル |
|---|---|
| COMSOLジオメトリー・メッシュ | [ジオメトリー](independent_assets/ccp_geometry_conference.svg) / [メッシュ](independent_assets/ccp_mesh_conference.svg) |
| データセット品質 | [応答多様性](independent_assets/ccp_dataset_response_coverage.svg) |
| 前処理 | [Z-score前](independent_assets/ccp_zscore_before.svg) / [Z-score後](independent_assets/ccp_zscore_after.svg) |
| 計算手順・loss | [Z-score計算](ccp_zscore_calculation.svg) / [loss計算](gec_ccp_loss_calculation.svg) / [簡略loss](gec_ccp_loss_design.svg) |
| センサー同化・入力最適化 | [疑似PAP逆問題](optimization_assets/pap_inverse_example/index.md) / [学会用最適化グラフ集](optimization_assets/index.md) |
| 全素材の詳細と選択指針 | [独立パーツ集](independent_assets/index.md) |
| 機械可読カタログ | [asset_catalog.csv](independent_assets/asset_catalog.csv) |

## 再生成

```powershell
.\.venv-test\Scripts\python.exe -W error experiments\conference\scripts\plot_gec_conference_independent_assets.py
.\.venv-test\Scripts\python.exe -W error experiments\conference\scripts\plot_gec_ccp_model_comparison_scatter.py
```

生成元は[`experiments/conference/scripts/`](../../experiments/conference/scripts/)にあります。
