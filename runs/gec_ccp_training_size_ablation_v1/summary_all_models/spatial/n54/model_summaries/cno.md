# cno: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- validation-only representative seed: `412`
- run: `runs/gec_ccp_nn_operator_comparison_v2_single_run_additions/seed_412/n78/cno`
- Common held-out representative case: `case_td003_pp0_3_gamma_004__steady`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0415 | 0.0144 | 0.0384 | 0.0239 | 0.0603 |
| `ni` | 13 | 0.0412 | 0.0144 | 0.0366 | 0.0245 | 0.0599 |
| `Te` | 13 | 0.0517 | 0.0172 | 0.0494 | 0.0307 | 0.0776 |
| `phi` | 13 | 0.0254 | 0.0060 | 0.0238 | 0.0163 | 0.0369 |

### ne

[![cno interp ne representative](../publication_by_field/cno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/cno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0307 | [PNG](../publication_by_field/cno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.pdf) |

### ni

[![cno interp ni representative](../publication_by_field/cno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/cno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0309 | [PNG](../publication_by_field/cno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.pdf) |

### Te

[![cno interp Te representative](../publication_by_field/cno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/cno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0340 | [PNG](../publication_by_field/cno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.pdf) |

### phi

[![cno interp phi representative](../publication_by_field/cno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/cno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0181 | [PNG](../publication_by_field/cno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.pdf) |

