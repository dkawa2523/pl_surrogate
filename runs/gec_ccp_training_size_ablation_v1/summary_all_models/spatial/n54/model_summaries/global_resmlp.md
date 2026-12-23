# global_resmlp: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- validation-only representative seed: `412`
- run: `runs/gec_ccp_nn_operator_comparison_v1/seed_412/n78/global_resmlp`
- Common held-out representative case: `case_td003_pp0_3_gamma_004__steady`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0463 | 0.0328 | 0.0375 | 0.0062 | 0.1138 |
| `ni` | 13 | 0.0458 | 0.0324 | 0.0365 | 0.0072 | 0.1129 |
| `Te` | 13 | 0.0656 | 0.0315 | 0.0647 | 0.0177 | 0.1172 |
| `phi` | 13 | 0.0254 | 0.0109 | 0.0251 | 0.0103 | 0.0394 |

### ne

[![global_resmlp interp ne representative](../publication_by_field/global_resmlp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/global_resmlp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0224 | [PNG](../publication_by_field/global_resmlp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.pdf) |

### ni

[![global_resmlp interp ni representative](../publication_by_field/global_resmlp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/global_resmlp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0216 | [PNG](../publication_by_field/global_resmlp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.pdf) |

### Te

[![global_resmlp interp Te representative](../publication_by_field/global_resmlp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/global_resmlp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0735 | [PNG](../publication_by_field/global_resmlp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.pdf) |

### phi

[![global_resmlp interp phi representative](../publication_by_field/global_resmlp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/global_resmlp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0364 | [PNG](../publication_by_field/global_resmlp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.pdf) |

