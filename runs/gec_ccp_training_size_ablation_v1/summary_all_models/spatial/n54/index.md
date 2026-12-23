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
| `global_mlp` | `interp` | 13 | 0.2860 | 0.2811 | 0.3132 | 0.1695 | 0.2625 |
| `global_resmlp` | `interp` | 13 | 0.0463 | 0.0458 | 0.0656 | 0.0254 | 0.0458 |
| `global_densemlp` | `interp` | 13 | 0.0726 | 0.0717 | 0.0734 | 0.0431 | 0.0652 |
| `unet` | `interp` | 13 | 0.0424 | 0.0405 | 0.0369 | 0.0238 | 0.0359 |
| `unetpp` | `interp` | 13 | 0.0650 | 0.0679 | 0.0489 | 0.0351 | 0.0542 |
| `fno` | `interp` | 13 | 0.0266 | 0.0261 | 0.0395 | 0.0187 | 0.0277 |
| `ffno` | `interp` | 13 | 0.0181 | 0.0180 | 0.0258 | 0.0117 | 0.0184 |
| `u_no` | `interp` | 13 | 0.0122 | 0.0118 | 0.0158 | 0.0071 | 0.0117 |
| `cno` | `interp` | 13 | 0.0415 | 0.0412 | 0.0517 | 0.0254 | 0.0400 |
| `deeponet_pod` | `interp` | 13 | 0.0294 | 0.0260 | 0.0437 | 0.0152 | 0.0286 |
| `deeponet_plasma` | `interp` | 13 | 0.1399 | 0.1266 | 0.2109 | 0.1302 | 0.1519 |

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
