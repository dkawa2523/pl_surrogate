# GEC-CCP 全11モデル：学習条件数アブレーション

本番validation 11件・test 13件を固定し、train 54・48・36・24件を同一seed 412で比較しています。

[![All-model accuracy](all_models_accuracy_vs_training_size.png)](all_models_accuracy_vs_training_size.png)

[精度ヒートマップ](all_models_accuracy_heatmaps.png)

[共通testケース空間誤差](all_models_common_case_spatial_error.png)

## 全testケースのcase-macro誤差

[![Case-macro relative RMSE](all_models_case_macro_relative_rmse.png)](all_models_case_macro_relative_rmse.png)

[![Case-macro relative gradient error](all_models_case_macro_relative_gradient_error.png)](all_models_case_macro_relative_gradient_error.png)

各case・各物性で相対誤差を計算し、4物性を均等平均してから固定test 13件を平均しています。勾配誤差は、両側の隣接点もplasmaである内部点だけを使い、マスク境界への人工的なゼロ落ちを除外しています。

- [case-macro全数値CSV](case_macro_errors_by_training_size.csv)

| Model | Family | n54 R² | n48 R² | n36 R² | n24 R² | n24 spatial ratio |
|---|---|---:|---:|---:|---:|---:|
| Global MLP | Neural network | 0.934163 | 0.922378 | 0.935502 | 0.943394 | 1.00× |
| ResMLP | Neural network | 0.997804 | 0.997223 | 0.994418 | 0.987703 | 4.69× |
| DenseMLP | Neural network | 0.996107 | 0.996607 | 0.987314 | 0.975103 | 5.82× |
| U-Net | Neural network | 0.998549 | 0.998148 | 0.997039 | 0.992491 | 4.56× |
| U-Net++ | Neural network | 0.996812 | 0.996543 | 0.993748 | 0.990033 | 3.70× |
| FNO | Neural operator | 0.998791 | 0.998537 | 0.997551 | 0.995714 | 4.17× |
| FFNO | Neural operator | 0.999468 | 0.999371 | 0.998787 | 0.997556 | 5.25× |
| U-NO | Neural operator | 0.999803 | 0.999783 | 0.999246 | 0.998140 | 9.00× |
| CNO | Neural operator | 0.997901 | 0.997728 | 0.996336 | 0.993409 | 3.16× |
| POD-DeepONet | Neural operator | 0.999149 | 0.998302 | 0.995708 | 0.992911 | 8.03× |
| DeepONet Plasma | Neural operator | 0.961123 | 0.958710 | 0.946739 | 0.917915 | 2.00× |

## 結論

- U-NOは全学習数で平均test R²が最高で、24件でも0.998140を維持しました。FFNO（0.997556）、FNO（0.995714）が続きます。
- 48件では主要モデルの平均R²低下は小さい一方、36件以下では空間誤差の増加が先に現れます。したがって、平均R²だけで学習データ削減を判断できません。
- 24件の集約空間品質スコアは、54件比でU-NO 9.00倍、POD-DeepONet 8.03倍、FFNO 5.25倍、FNO 4.17倍へ悪化しました。U-NOの倍率が大きいのは、54件時の誤差が非常に小さいためでもあります。
- Global MLPは学習数に対して単調に悪化しませんが、絶対精度と共通ケース誤差が一貫して低水準です。少数データへの頑健性ではなく、モデル容量不足による高い誤差床と解釈します。

共通testケース（4物性平均relative RMSE）の代表値：

| Model | n54 | n48 | n36 | n24 |
|---|---:|---:|---:|---:|
| U-NO | 0.9% | 1.0% | 1.7% | 4.2% |
| FFNO | 1.4% | 1.4% | 2.7% | 5.3% |
| FNO | 2.1% | 2.3% | 4.1% | 6.9% |
| CNO | 2.8% | 3.1% | 4.4% | 8.0% |
| POD-DeepONet | 2.3% | 3.5% | 7.8% | 10.2% |

## 比較条件と解釈上の注意

- 78条件をtrain 54 / validation 11 / test 13に分割した本番seed 412を基準に、trainだけをmaximinで48→36→24件へ入れ子状に間引きました。validationとtestのcase IDは全モデル・全学習数で同一です。
- 各モデルのアーキテクチャ、損失、epochなどは採用済み54件設定を固定し、少数データ向けの再チューニングは行っていません。
- 共通ケース空間誤差は1つの固定testケースを可視化比較した補助指標です。全test条件の傾向には集約空間品質スコアを併用してください。
- seed 412の単一分割・各1学習の比較であり、モデル順位の統計的不確実性は評価していません。

- [全数値CSV](all_models_accuracy_by_training_size.csv)
- [固定split監査](fixed_split_audit.csv)
- 空間分布: [54件](spatial/n54/index.md) / [48件](spatial/n48/index.md) / [36件](spatial/n36/index.md) / [24件](spatial/n24/index.md)
