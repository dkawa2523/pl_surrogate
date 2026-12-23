# deeponet_plasma: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- validation-only representative seed: `412`
- run: `runs/gec_ccp_nn_operator_comparison_v2_single_run_additions/seed_412/n78/deeponet_plasma`
- Common held-out representative case: `case_td003_pp0_3_gamma_004__steady`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.1399 | 0.0561 | 0.1293 | 0.0872 | 0.2587 |
| `ni` | 13 | 0.1266 | 0.0478 | 0.1259 | 0.0789 | 0.2129 |
| `Te` | 13 | 0.2109 | 0.0454 | 0.2089 | 0.1476 | 0.2971 |
| `phi` | 13 | 0.1302 | 0.0230 | 0.1239 | 0.1013 | 0.1743 |

### ne

[![deeponet_plasma interp ne representative](../publication_by_field/deeponet_plasma/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/deeponet_plasma/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0953 | [PNG](../publication_by_field/deeponet_plasma/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.pdf) |

### ni

[![deeponet_plasma interp ni representative](../publication_by_field/deeponet_plasma/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/deeponet_plasma/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0828 | [PNG](../publication_by_field/deeponet_plasma/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.pdf) |

### Te

[![deeponet_plasma interp Te representative](../publication_by_field/deeponet_plasma/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/deeponet_plasma/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.1955 | [PNG](../publication_by_field/deeponet_plasma/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.pdf) |

### phi

[![deeponet_plasma interp phi representative](../publication_by_field/deeponet_plasma/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/deeponet_plasma/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.1262 | [PNG](../publication_by_field/deeponet_plasma/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.pdf) |

