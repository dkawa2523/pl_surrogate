# GEC-CCP 学習条件数アブレーション

本番validation 11件・test 13件を固定し、元のtrain 54件だけをnested maximin subsetで48・36・24件へ減らした結果です。

## 結論

- **FFNOが最もデータ効率に優れます。** 48件では平均plasma R²の低下が `-0.000097`、空間品質スコアは54件の `1.23倍` に留まりました。
- **DeepONetはデータ減少に敏感です。** 24件では平均plasma R²が `0.992911`、空間品質スコアは54件の `8.03倍` まで悪化しました。
- **Global MLPは非単調です。** 24件の平均R²は54件比 `+0.009231`、共通testケースの4物性平均rel.RMSEも `0.86倍` と改善しました。ただし改善は主に密度で、同ケースの電子温度・電位誤差は増加しています。maximin subsetの配置効果が件数効果を上回ったため、少ないほど高精度とは解釈できません。
- 空間分布精度を維持した削減案としては **FFNO・48件** が第一候補です。36件以下ではFFNOでも空間品質スコアが2.42倍以上となるため、R²が高くても局所場の劣化に注意が必要です。
- 本結果はseed 412・1つのdeterministic subsetによる比較です。統計的なデータ数依存性を主張する場合は、学習seedまたはsubset seedを増やしてください。

## 精度グラフ

[![Accuracy versus training size](accuracy_vs_training_size.png)](accuracy_vs_training_size.png)

[Per-field plasma-region R²](field_r2_vs_training_size.png)

[Nested condition-space coverage](sampling_coverage.png)

[Common-test-case spatial error](representative_case_error_vs_training_size.png)

空間分布図: [54件](spatial/n54/index.md) / [48件](spatial/n48/index.md) / [36件](spatial/n36/index.md) / [24件](spatial/n24/index.md)

| Model | Train | Mean plasma R² | Spatial score | ΔR² vs 54 | Score ratio vs 54 |
|---|---:|---:|---:|---:|---:|
| FFNO | 54 | 0.999468 | 0.000492098 | +0.000000 | 1.000 |
| FFNO | 48 | 0.999371 | 0.000605721 | -0.000097 | 1.231 |
| FFNO | 36 | 0.998787 | 0.00119021 | -0.000681 | 2.419 |
| FFNO | 24 | 0.997556 | 0.00258532 | -0.001912 | 5.254 |
| DeepONet (POD) | 54 | 0.999149 | 0.000984208 | +0.000000 | 1.000 |
| DeepONet (POD) | 48 | 0.998302 | 0.00190964 | -0.000847 | 1.940 |
| DeepONet (POD) | 36 | 0.995708 | 0.00526581 | -0.003442 | 5.350 |
| DeepONet (POD) | 24 | 0.992911 | 0.00790492 | -0.006239 | 8.032 |
| Global MLP | 54 | 0.934163 | 0.0466551 | +0.000000 | 1.000 |
| Global MLP | 48 | 0.922378 | 0.0540165 | -0.011785 | 1.158 |
| Global MLP | 36 | 0.935502 | 0.0510615 | +0.001339 | 1.094 |
| Global MLP | 24 | 0.943394 | 0.0464781 | +0.009231 | 0.996 |

- [Machine-readable accuracy table](accuracy_by_training_size.csv)
- [Frozen split audit](fixed_split_audit.csv)
- [Training status and runtimes](training_status.csv)
- [Common-test-case spatial metrics and plot paths](representative_case_metrics.csv)
- Sampling design: `configs/experimental/gec_ccp_training_size_ablation_v1/coverage_summary.csv`
