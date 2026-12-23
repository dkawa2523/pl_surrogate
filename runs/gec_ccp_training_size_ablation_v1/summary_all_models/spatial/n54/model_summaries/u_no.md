# u_no: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- validation-only representative seed: `412`
- run: `runs/gec_ccp_nn_operator_comparison_v1/seed_412/n78/u_no`
- Common held-out representative case: `case_td003_pp0_3_gamma_004__steady`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0122 | 0.0041 | 0.0129 | 0.0077 | 0.0196 |
| `ni` | 13 | 0.0118 | 0.0038 | 0.0131 | 0.0065 | 0.0171 |
| `Te` | 13 | 0.0158 | 0.0042 | 0.0146 | 0.0106 | 0.0225 |
| `phi` | 13 | 0.0071 | 0.0017 | 0.0074 | 0.0050 | 0.0095 |

### ne

[![u_no interp ne representative](../publication_by_field/u_no/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/u_no/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0083 | [PNG](../publication_by_field/u_no/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/u_no/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.pdf) |

### ni

[![u_no interp ni representative](../publication_by_field/u_no/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/u_no/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0086 | [PNG](../publication_by_field/u_no/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/u_no/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.pdf) |

### Te

[![u_no interp Te representative](../publication_by_field/u_no/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/u_no/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0142 | [PNG](../publication_by_field/u_no/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/u_no/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.pdf) |

### phi

[![u_no interp phi representative](../publication_by_field/u_no/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/u_no/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0058 | [PNG](../publication_by_field/u_no/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/u_no/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.pdf) |

