# global_resmlp: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- validation-only representative seed: `412`
- run: `runs/gec_ccp_training_size_ablation_v1/n48/global_resmlp`
- Common held-out representative case: `case_td003_pp0_3_gamma_004__steady`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0497 | 0.0297 | 0.0497 | 0.0124 | 0.0974 |
| `ni` | 13 | 0.0492 | 0.0292 | 0.0483 | 0.0125 | 0.0958 |
| `Te` | 13 | 0.0855 | 0.0609 | 0.0612 | 0.0176 | 0.2270 |
| `phi` | 13 | 0.0294 | 0.0194 | 0.0236 | 0.0079 | 0.0685 |

### ne

[![global_resmlp interp ne representative](../publication_by_field/global_resmlp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/global_resmlp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0212 | [PNG](../publication_by_field/global_resmlp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.pdf) |

### ni

[![global_resmlp interp ni representative](../publication_by_field/global_resmlp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/global_resmlp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0211 | [PNG](../publication_by_field/global_resmlp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.pdf) |

### Te

[![global_resmlp interp Te representative](../publication_by_field/global_resmlp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/global_resmlp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0356 | [PNG](../publication_by_field/global_resmlp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.pdf) |

### phi

[![global_resmlp interp phi representative](../publication_by_field/global_resmlp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/global_resmlp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0180 | [PNG](../publication_by_field/global_resmlp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.pdf) |

