# GEC-CCP n78: Truth / Prediction / Spatial error

Validation-onlyで選んだ各モデルについて、物性ごとの真値・予測値・空間誤差をまとめたページです。

- 対象物性: `ne`, `ni`, `Te`, `phi`
- 図の並び: Structure / Mask、Truth、Prediction、Signed error
- Truth / Predictionはケース内で同一カラースケール
- Signed error: `100 * (prediction - truth) / max(|truth|)`（plasma target内）
- 代表ケース: 4物性平均rel.RMSEのbest / p25 / median / p75 / worst
- 誤差色域: interp `±30%`

## 全テストケースの物性別平均相対RMSE

値はvalidation-onlyで選んだ代表seedの全テストケースから計算しています。3 seed平均ではありません。

| モデル | split | cases | `ne` | `ni` | `Te` | `phi` | 4物性平均 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `global_mlp` | `interp` | 13 | 0.1867 | 0.1827 | 0.2740 | 0.1662 | 0.2024 |
| `global_resmlp` | `interp` | 13 | 0.0679 | 0.0667 | 0.1094 | 0.0626 | 0.0766 |
| `global_densemlp` | `interp` | 13 | 0.1369 | 0.1354 | 0.1548 | 0.0968 | 0.1310 |
| `unet` | `interp` | 13 | 0.0945 | 0.0925 | 0.0572 | 0.0449 | 0.0723 |
| `unetpp` | `interp` | 13 | 0.1101 | 0.1135 | 0.0786 | 0.0591 | 0.0903 |
| `fno` | `interp` | 13 | 0.0496 | 0.0478 | 0.0614 | 0.0363 | 0.0488 |
| `ffno` | `interp` | 13 | 0.0375 | 0.0372 | 0.0435 | 0.0225 | 0.0352 |
| `u_no` | `interp` | 13 | 0.0295 | 0.0284 | 0.0330 | 0.0183 | 0.0273 |
| `cno` | `interp` | 13 | 0.0710 | 0.0703 | 0.0770 | 0.0391 | 0.0643 |
| `deeponet_pod` | `interp` | 13 | 0.0678 | 0.0684 | 0.0788 | 0.0471 | 0.0655 |
| `deeponet_plasma` | `interp` | 13 | 0.1908 | 0.1697 | 0.2756 | 0.1661 | 0.2006 |

## モデル別ページ

- [global_mlp](model_summaries/global_mlp.md) — representative seed `412`; interp × 4物性 × 5代表ケース
- [global_resmlp](model_summaries/global_resmlp.md) — representative seed `412`; interp × 4物性 × 5代表ケース
- [global_densemlp](model_summaries/global_densemlp.md) — representative seed `412`; interp × 4物性 × 5代表ケース
- [unet](model_summaries/unet.md) — representative seed `412`; interp × 4物性 × 5代表ケース
- [unetpp](model_summaries/unetpp.md) — representative seed `412`; interp × 4物性 × 5代表ケース
- [fno](model_summaries/fno.md) — representative seed `412`; interp × 4物性 × 5代表ケース
- [ffno](model_summaries/ffno.md) — representative seed `412`; interp × 4物性 × 5代表ケース
- [u_no](model_summaries/u_no.md) — representative seed `412`; interp × 4物性 × 5代表ケース
- [cno](model_summaries/cno.md) — representative seed `412`; interp × 4物性 × 5代表ケース
- [deeponet_pod](model_summaries/deeponet_pod.md) — representative seed `412`; interp × 4物性 × 5代表ケース
- [deeponet_plasma](model_summaries/deeponet_plasma.md) — representative seed `412`; interp × 4物性 × 5代表ケース

## 完全性

- requested / plotted models: `11` / `11`
- all-case metric rows: `143`
- selected model/split/case rows: `11`
- PNG/PDF pairs: `44`
- skipped models: `0`

## CSV

- [model_field_summary.csv](model_field_summary.csv): モデル×split×物性の全ケース集約
- [publication_field_plots.csv](publication_field_plots.csv): 全44代表図のパスとrel.RMSE
- [selected_spatial_plots.csv](selected_spatial_plots.csv): 代表ケース選択
- [spatial_plot_summary.csv](spatial_plot_summary.csv): 全143ケースの物性別誤差
- [skipped_models.csv](skipped_models.csv)

## 解釈上の注意

- 各モデルのmedianケースは誤差順位から個別に選ぶため、モデル間で同一caseとは限りません。
- 空間図はvalidation履歴だけで選んだ代表seedであり、テスト指標によるseed選択はしていません。
- `Td`と構造IDが1対1対応するため、本図だけから構造入力の因果効果や未見構造汎化は評価できません。
