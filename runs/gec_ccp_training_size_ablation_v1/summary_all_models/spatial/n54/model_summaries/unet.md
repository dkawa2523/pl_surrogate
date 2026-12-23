# unet: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- validation-only representative seed: `412`
- run: `runs/gec_ccp_nn_operator_comparison_v1/seed_412/n78/unet`
- Common held-out representative case: `case_td003_pp0_3_gamma_004__steady`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0424 | 0.0156 | 0.0401 | 0.0245 | 0.0679 |
| `ni` | 13 | 0.0405 | 0.0145 | 0.0361 | 0.0229 | 0.0604 |
| `Te` | 13 | 0.0369 | 0.0078 | 0.0356 | 0.0251 | 0.0530 |
| `phi` | 13 | 0.0238 | 0.0043 | 0.0235 | 0.0186 | 0.0327 |

### ne

[![unet interp ne representative](../publication_by_field/unet/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/unet/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0318 | [PNG](../publication_by_field/unet/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unet/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.pdf) |

### ni

[![unet interp ni representative](../publication_by_field/unet/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/unet/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0305 | [PNG](../publication_by_field/unet/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unet/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.pdf) |

### Te

[![unet interp Te representative](../publication_by_field/unet/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/unet/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0349 | [PNG](../publication_by_field/unet/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unet/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.pdf) |

### phi

[![unet interp phi representative](../publication_by_field/unet/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/unet/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0190 | [PNG](../publication_by_field/unet/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unet/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.pdf) |

