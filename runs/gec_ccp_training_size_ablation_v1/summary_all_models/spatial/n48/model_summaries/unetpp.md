# unetpp: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- validation-only representative seed: `412`
- run: `runs/gec_ccp_training_size_ablation_v1/n48/unetpp`
- Common held-out representative case: `case_td003_pp0_3_gamma_004__steady`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0692 | 0.0257 | 0.0587 | 0.0398 | 0.1062 |
| `ni` | 13 | 0.0718 | 0.0288 | 0.0571 | 0.0402 | 0.1179 |
| `Te` | 13 | 0.0477 | 0.0116 | 0.0454 | 0.0356 | 0.0770 |
| `phi` | 13 | 0.0349 | 0.0043 | 0.0339 | 0.0295 | 0.0439 |

### ne

[![unetpp interp ne representative](../publication_by_field/unetpp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/unetpp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0534 | [PNG](../publication_by_field/unetpp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unetpp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.pdf) |

### ni

[![unetpp interp ni representative](../publication_by_field/unetpp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/unetpp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0563 | [PNG](../publication_by_field/unetpp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unetpp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.pdf) |

### Te

[![unetpp interp Te representative](../publication_by_field/unetpp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/unetpp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0370 | [PNG](../publication_by_field/unetpp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unetpp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.pdf) |

### phi

[![unetpp interp phi representative](../publication_by_field/unetpp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/unetpp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0339 | [PNG](../publication_by_field/unetpp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unetpp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.pdf) |

