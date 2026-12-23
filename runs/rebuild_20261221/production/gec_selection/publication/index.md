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
| `global_mlp` | `interp` | 13 | 0.3782 | 0.3723 | 0.3820 | 0.2070 | 0.3349 |
| `global_mlp` | `extrap` | 24 | 0.7663 | 0.7633 | 0.7412 | 0.6383 | 0.7273 |
| `global_resmlp` | `interp` | 13 | 0.0489 | 0.0487 | 0.0734 | 0.0322 | 0.0508 |
| `global_resmlp` | `extrap` | 24 | 0.7420 | 0.7395 | 0.7313 | 0.5962 | 0.7023 |
| `global_densemlp` | `interp` | 13 | 0.0438 | 0.0432 | 0.0543 | 0.0305 | 0.0429 |
| `global_densemlp` | `extrap` | 24 | 0.7502 | 0.7473 | 0.7292 | 0.6287 | 0.7138 |
| `deeponet_pod` | `interp` | 13 | 0.1045 | 0.1087 | 0.1017 | 0.0564 | 0.0928 |
| `deeponet_pod` | `extrap` | 24 | 0.7109 | 0.7133 | 0.7129 | 0.5938 | 0.6827 |
| `unet` | `interp` | 13 | 0.0892 | 0.0863 | 0.0558 | 0.0441 | 0.0689 |
| `unet` | `extrap` | 24 | 0.5398 | 0.5351 | 0.7321 | 0.6289 | 0.6090 |
| `unetpp` | `interp` | 13 | 0.0662 | 0.0686 | 0.0482 | 0.0352 | 0.0546 |
| `unetpp` | `extrap` | 24 | 0.4624 | 0.4683 | 0.6825 | 0.5433 | 0.5391 |
| `unetpp_attn` | `interp` | 13 | 0.0692 | 0.0684 | 0.0455 | 0.0330 | 0.0540 |
| `unetpp_attn` | `extrap` | 24 | 0.5745 | 0.5723 | 0.6859 | 0.5379 | 0.5927 |
| `unet_operator_v2` | `interp` | 13 | 0.0285 | 0.0281 | 0.0299 | 0.0168 | 0.0258 |
| `unet_operator_v2` | `extrap` | 24 | 0.6474 | 0.6408 | 0.7226 | 0.6266 | 0.6594 |
| `fno` | `interp` | 13 | 0.0441 | 0.0437 | 0.0564 | 0.0309 | 0.0438 |
| `fno` | `extrap` | 24 | 0.7351 | 0.7301 | 0.7097 | 0.5976 | 0.6931 |
| `ffno` | `interp` | 13 | 0.0349 | 0.0347 | 0.0416 | 0.0209 | 0.0330 |
| `ffno` | `extrap` | 24 | 0.7283 | 0.7263 | 0.7124 | 0.6033 | 0.6926 |
| `coord_mlp_fourier` | `interp` | 13 | 0.0502 | 0.0493 | 0.0546 | 0.0395 | 0.0484 |
| `coord_mlp_fourier` | `extrap` | 24 | 0.7328 | 0.7293 | 0.6947 | 0.5714 | 0.6820 |
| `coord_mlp_siren` | `interp` | 13 | 0.1029 | 0.0984 | 0.1101 | 0.0706 | 0.0955 |
| `coord_mlp_siren` | `extrap` | 24 | 0.6665 | 0.6734 | 0.7082 | 0.5848 | 0.6582 |
| `coord_mlp_pod_residual` | `interp` | 13 | 0.0322 | 0.0389 | 0.0659 | 0.0271 | 0.0410 |
| `coord_mlp_pod_residual` | `extrap` | 24 | 0.7074 | 0.6999 | 0.6968 | 0.5790 | 0.6708 |
| `u_no` | `interp` | 13 | 0.0199 | 0.0195 | 0.0243 | 0.0127 | 0.0191 |
| `u_no` | `extrap` | 24 | 0.6354 | 0.6331 | 0.7129 | 0.6010 | 0.6456 |
| `cno` | `interp` | 13 | 0.0424 | 0.0428 | 0.0428 | 0.0241 | 0.0380 |
| `cno` | `extrap` | 24 | 0.6510 | 0.6469 | 0.7457 | 0.6300 | 0.6684 |
| `cno_operator_unet` | `interp` | 13 | 0.0261 | 0.0247 | 0.0258 | 0.0135 | 0.0225 |
| `cno_operator_unet` | `extrap` | 24 | 0.7156 | 0.7120 | 0.7107 | 0.6080 | 0.6866 |
| `geom_deeponet_pod` | `interp` | 13 | 0.1045 | 0.1087 | 0.1017 | 0.0564 | 0.0928 |
| `geom_deeponet_pod` | `extrap` | 24 | 0.7109 | 0.7133 | 0.7129 | 0.5938 | 0.6827 |
| `geom_deeponet_siren` | `interp` | 13 | 0.2754 | 0.2627 | 0.3109 | 0.2505 | 0.2749 |
| `geom_deeponet_siren` | `extrap` | 24 | 0.7430 | 0.7373 | 0.7908 | 0.6550 | 0.7315 |
| `deeponet_plasma` | `interp` | 13 | 0.1709 | 0.1640 | 0.2299 | 0.1418 | 0.1767 |
| `deeponet_plasma` | `extrap` | 24 | 0.6978 | 0.6782 | 0.7188 | 0.6499 | 0.6862 |

## モデル別ページ

- [global_mlp](model_summaries/global_mlp.md) interp / extrap × 4物性 × 5代表ケース
- [global_resmlp](model_summaries/global_resmlp.md) interp / extrap × 4物性 × 5代表ケース
- [global_densemlp](model_summaries/global_densemlp.md) interp / extrap × 4物性 × 5代表ケース
- [deeponet_pod](model_summaries/deeponet_pod.md) interp / extrap × 4物性 × 5代表ケース
- [unet](model_summaries/unet.md) interp / extrap × 4物性 × 5代表ケース
- [unetpp](model_summaries/unetpp.md) interp / extrap × 4物性 × 5代表ケース
- [unetpp_attn](model_summaries/unetpp_attn.md) interp / extrap × 4物性 × 5代表ケース
- [unet_operator_v2](model_summaries/unet_operator_v2.md) interp / extrap × 4物性 × 5代表ケース
- [fno](model_summaries/fno.md) interp / extrap × 4物性 × 5代表ケース
- [ffno](model_summaries/ffno.md) interp / extrap × 4物性 × 5代表ケース
- [coord_mlp_fourier](model_summaries/coord_mlp_fourier.md) interp / extrap × 4物性 × 5代表ケース
- [coord_mlp_siren](model_summaries/coord_mlp_siren.md) interp / extrap × 4物性 × 5代表ケース
- [coord_mlp_pod_residual](model_summaries/coord_mlp_pod_residual.md) interp / extrap × 4物性 × 5代表ケース
- [u_no](model_summaries/u_no.md) interp / extrap × 4物性 × 5代表ケース
- [cno](model_summaries/cno.md) interp / extrap × 4物性 × 5代表ケース
- [cno_operator_unet](model_summaries/cno_operator_unet.md) interp / extrap × 4物性 × 5代表ケース
- [geom_deeponet_pod](model_summaries/geom_deeponet_pod.md) interp / extrap × 4物性 × 5代表ケース
- [geom_deeponet_siren](model_summaries/geom_deeponet_siren.md) interp / extrap × 4物性 × 5代表ケース
- [deeponet_plasma](model_summaries/deeponet_plasma.md) interp / extrap × 4物性 × 5代表ケース

## 完全性

- requested / plotted models: `19` / `19`
- all-case metric rows: `703`
- selected model/split/case rows: `190`
- PNG/PDF pairs: `760`

## CSV

- [model_field_summary.csv](model_field_summary.csv): モデル×split×物性の全ケース集約
- [publication_field_plots.csv](publication_field_plots.csv): 全760代表図のパスとrel.RMSE
- [selected_spatial_plots.csv](selected_spatial_plots.csv): 代表ケース選択
- [spatial_plot_summary.csv](spatial_plot_summary.csv): 全703ケースの物性別誤差

## 解釈上の注意

- 各モデルのmedianケースは誤差順位から個別に選ぶため、モデル間で同一caseとは限りません。
- 空間図はvalidation履歴だけで選んだ代表seedであり、テスト指標によるseed選択はしていません。
- `Td`と構造IDが1対1対応するため、本図だけから構造入力の因果効果や未見構造汎化は評価できません。
