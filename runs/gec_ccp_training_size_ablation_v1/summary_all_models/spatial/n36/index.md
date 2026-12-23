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
| `global_mlp` | `interp` | 13 | 0.2562 | 0.2521 | 0.2671 | 0.1559 | 0.2328 |
| `global_resmlp` | `interp` | 13 | 0.0553 | 0.0550 | 0.0905 | 0.0407 | 0.0604 |
| `global_densemlp` | `interp` | 13 | 0.1305 | 0.1290 | 0.1187 | 0.0654 | 0.1109 |
| `unet` | `interp` | 13 | 0.0542 | 0.0575 | 0.0438 | 0.0295 | 0.0462 |
| `unetpp` | `interp` | 13 | 0.0813 | 0.0833 | 0.0655 | 0.0460 | 0.0690 |
| `fno` | `interp` | 13 | 0.0384 | 0.0365 | 0.0489 | 0.0257 | 0.0374 |
| `ffno` | `interp` | 13 | 0.0267 | 0.0266 | 0.0334 | 0.0158 | 0.0256 |
| `u_no` | `interp` | 13 | 0.0193 | 0.0186 | 0.0210 | 0.0109 | 0.0174 |
| `cno` | `interp` | 13 | 0.0542 | 0.0537 | 0.0625 | 0.0303 | 0.0502 |
| `deeponet_pod` | `interp` | 13 | 0.0476 | 0.0519 | 0.0638 | 0.0354 | 0.0497 |
| `deeponet_plasma` | `interp` | 13 | 0.1599 | 0.1444 | 0.2311 | 0.1450 | 0.1701 |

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
