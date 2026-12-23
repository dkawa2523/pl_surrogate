# deeponet_plasma: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- validation-only representative seed: `412`
- run: `runs/gec_ccp_training_size_ablation_v1/n36/deeponet_plasma`
- Common held-out representative case: `case_td003_pp0_3_gamma_004__steady`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.1599 | 0.0573 | 0.1393 | 0.1036 | 0.2736 |
| `ni` | 13 | 0.1444 | 0.0468 | 0.1314 | 0.0958 | 0.2304 |
| `Te` | 13 | 0.2311 | 0.0603 | 0.2266 | 0.1532 | 0.3575 |
| `phi` | 13 | 0.1450 | 0.0321 | 0.1353 | 0.1064 | 0.2224 |

### ne

[![deeponet_plasma interp ne representative](../publication_by_field/deeponet_plasma/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/deeponet_plasma/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.1230 | [PNG](../publication_by_field/deeponet_plasma/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.pdf) |

### ni

[![deeponet_plasma interp ni representative](../publication_by_field/deeponet_plasma/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/deeponet_plasma/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.1150 | [PNG](../publication_by_field/deeponet_plasma/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.pdf) |

### Te

[![deeponet_plasma interp Te representative](../publication_by_field/deeponet_plasma/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/deeponet_plasma/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.2266 | [PNG](../publication_by_field/deeponet_plasma/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.pdf) |

### phi

[![deeponet_plasma interp phi representative](../publication_by_field/deeponet_plasma/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/deeponet_plasma/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.1432 | [PNG](../publication_by_field/deeponet_plasma/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.pdf) |

