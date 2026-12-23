# cno: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- validation-only representative seed: `412`
- run: `runs/gec_ccp_training_size_ablation_v1/n36/cno`
- Common held-out representative case: `case_td003_pp0_3_gamma_004__steady`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0542 | 0.0153 | 0.0521 | 0.0352 | 0.0823 |
| `ni` | 13 | 0.0537 | 0.0145 | 0.0510 | 0.0360 | 0.0799 |
| `Te` | 13 | 0.0625 | 0.0226 | 0.0591 | 0.0348 | 0.1071 |
| `phi` | 13 | 0.0303 | 0.0050 | 0.0314 | 0.0220 | 0.0396 |

### ne

[![cno interp ne representative](../publication_by_field/cno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/cno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0521 | [PNG](../publication_by_field/cno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.pdf) |

### ni

[![cno interp ni representative](../publication_by_field/cno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/cno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0510 | [PNG](../publication_by_field/cno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.pdf) |

### Te

[![cno interp Te representative](../publication_by_field/cno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/cno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0429 | [PNG](../publication_by_field/cno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.pdf) |

### phi

[![cno interp phi representative](../publication_by_field/cno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/cno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0284 | [PNG](../publication_by_field/cno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.pdf) |

