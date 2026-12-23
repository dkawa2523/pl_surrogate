# ffno: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- validation-only representative seed: `412`
- run: `runs/gec_ccp_training_size_ablation_v1/n24/ffno`
- Common held-out representative case: `case_td003_pp0_3_gamma_004__steady`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0375 | 0.0136 | 0.0348 | 0.0223 | 0.0712 |
| `ni` | 13 | 0.0372 | 0.0129 | 0.0344 | 0.0224 | 0.0683 |
| `Te` | 13 | 0.0435 | 0.0183 | 0.0402 | 0.0253 | 0.0832 |
| `phi` | 13 | 0.0225 | 0.0091 | 0.0194 | 0.0155 | 0.0505 |

### ne

[![ffno interp ne representative](../publication_by_field/ffno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/ffno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0712 | [PNG](../publication_by_field/ffno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/ffno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.pdf) |

### ni

[![ffno interp ni representative](../publication_by_field/ffno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/ffno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0683 | [PNG](../publication_by_field/ffno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/ffno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.pdf) |

### Te

[![ffno interp Te representative](../publication_by_field/ffno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/ffno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0447 | [PNG](../publication_by_field/ffno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/ffno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.pdf) |

### phi

[![ffno interp phi representative](../publication_by_field/ffno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/ffno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0286 | [PNG](../publication_by_field/ffno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/ffno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.pdf) |

