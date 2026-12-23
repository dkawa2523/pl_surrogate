# GEC-CCP n78 Truth / Prediction / Spatial error

Validation-onlyで選んだ各モデルについて、物性ごとの真値・予測値・空間誤差をまとめたページです。

- 対象物性: `ne`, `ni`, `Te`, `phi`
- 図の並び: Structure / Mask、Truth、Prediction、Signed error
- Truth / Predictionはケース内で同一カラースケール
- Signed error: `100 * (prediction - truth) / max(|truth|)`（plasma target内）
- 代表ケース: 4物性平均rel.RMSEのbest / p25 / median / p75 / worst
- 誤差色域: interp `±30%`, extrap `±100%`
- `extrap`は未見構造ではなく、PP0=1 train / PP0=3 validation / PP0=5 testの条件外挿

## 全テストケースの物性別平均相対RMSE

値はvalidation-onlyで選んだ代表seedの全テストケースから計算しています。3 seed平均ではありません。

| モデル | split | cases | `ne` | `ni` | `Te` | `phi` | 4物性平均 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `global_mlp` | `interp` | 13 | 0.3724 | 0.3662 | 0.3765 | 0.1911 | 0.3266 |
| `global_mlp` | `extrap` | 24 | 0.6473 | 0.6442 | 0.7264 | 0.6384 | 0.6641 |
| `deeponet_pod` | `interp` | 13 | 0.0606 | 0.0577 | 0.0713 | 0.0388 | 0.0571 |
| `deeponet_pod` | `extrap` | 24 | 0.7010 | 0.6966 | 0.7116 | 0.5945 | 0.6759 |
| `fno` | `interp` | 13 | 0.0266 | 0.0261 | 0.0395 | 0.0187 | 0.0277 |
| `fno` | `extrap` | 24 | 0.7009 | 0.6983 | 0.6966 | 0.5823 | 0.6695 |

## モデル別ページ

- [global_mlp](model_summaries/global_mlp.md) interp / extrap × 4物性 × 5代表ケース
- [deeponet_pod](model_summaries/deeponet_pod.md) interp / extrap × 4物性 × 5代表ケース
- [fno](model_summaries/fno.md) interp / extrap × 4物性 × 5代表ケース

## 完全性

- requested / plotted models: `3` / `3`
- all-case metric rows: `111`
- selected model/split/case rows: `30`
- PNG/PDF pairs: `120`

## CSV

- [model_field_summary.csv](model_field_summary.csv): モデル×split×物性の全ケース集約
- [publication_field_plots.csv](publication_field_plots.csv): 全120代表図のパスとrel.RMSE
- [selected_spatial_plots.csv](selected_spatial_plots.csv): 代表ケース選択
- [spatial_plot_summary.csv](spatial_plot_summary.csv): 全111ケースの物性別誤差

## 解釈上の注意

- 各モデルのmedianケースは誤差順位から個別に選ぶため、モデル間で同一caseとは限りません。
- 空間図はvalidation履歴だけで選んだ代表seedであり、テスト指標によるseed選択はしていません。
- `Td`と構造IDが1対1対応するため、本図だけから構造入力の因果効果や未見構造汎化は評価できません。
