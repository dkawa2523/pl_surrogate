# fno: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- validation-only representative seed: `412`
- run: `runs/gec_ccp_training_size_ablation_v1/n36/fno`
- Common held-out representative case: `case_td003_pp0_3_gamma_004__steady`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0384 | 0.0099 | 0.0357 | 0.0227 | 0.0543 |
| `ni` | 13 | 0.0365 | 0.0098 | 0.0347 | 0.0218 | 0.0527 |
| `Te` | 13 | 0.0489 | 0.0174 | 0.0436 | 0.0320 | 0.0925 |
| `phi` | 13 | 0.0257 | 0.0034 | 0.0255 | 0.0196 | 0.0322 |

### ne

[![fno interp ne representative](../publication_by_field/fno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/fno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0510 | [PNG](../publication_by_field/fno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/fno/ne/interp/representative_case_td003_pp0_3_gamma_004__steady_ne.pdf) |

### ni

[![fno interp ni representative](../publication_by_field/fno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/fno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0527 | [PNG](../publication_by_field/fno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/fno/ni/interp/representative_case_td003_pp0_3_gamma_004__steady_ni.pdf) |

### Te

[![fno interp Te representative](../publication_by_field/fno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/fno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0357 | [PNG](../publication_by_field/fno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/fno/Te/interp/representative_case_td003_pp0_3_gamma_004__steady_Te.pdf) |

### phi

[![fno interp phi representative](../publication_by_field/fno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/fno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| representative | `case_td003_pp0_3_gamma_004__steady` | 0.0249 | [PNG](../publication_by_field/fno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/fno/phi/interp/representative_case_td003_pp0_3_gamma_004__steady_phi.pdf) |

