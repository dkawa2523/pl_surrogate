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
| `global_mlp` | `interp` | 13 | 0.3496 | 0.3445 | 0.3393 | 0.1705 | 0.3010 |
| `global_resmlp` | `interp` | 13 | 0.0497 | 0.0492 | 0.0855 | 0.0294 | 0.0534 |
| `global_densemlp` | `interp` | 13 | 0.0518 | 0.0512 | 0.0693 | 0.0382 | 0.0526 |
| `unet` | `interp` | 13 | 0.0520 | 0.0508 | 0.0382 | 0.0243 | 0.0413 |
| `unetpp` | `interp` | 13 | 0.0692 | 0.0718 | 0.0477 | 0.0349 | 0.0559 |
| `fno` | `interp` | 13 | 0.0288 | 0.0286 | 0.0425 | 0.0201 | 0.0300 |
| `ffno` | `interp` | 13 | 0.0199 | 0.0199 | 0.0273 | 0.0127 | 0.0199 |
| `u_no` | `interp` | 13 | 0.0126 | 0.0119 | 0.0168 | 0.0074 | 0.0122 |
| `cno` | `interp` | 13 | 0.0466 | 0.0457 | 0.0454 | 0.0259 | 0.0409 |
| `deeponet_pod` | `interp` | 13 | 0.0371 | 0.0387 | 0.0516 | 0.0204 | 0.0370 |
| `deeponet_plasma` | `interp` | 13 | 0.1439 | 0.1291 | 0.2136 | 0.1324 | 0.1548 |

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
