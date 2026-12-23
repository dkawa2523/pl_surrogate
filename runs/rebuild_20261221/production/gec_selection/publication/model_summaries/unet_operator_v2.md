# unet_operator_v2: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/unet_operator_v2`
- extrap validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/unet_operator_v2`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0285 | 0.0121 | 0.0287 | 0.0168 | 0.0577 |
| `ni` | 13 | 0.0281 | 0.0114 | 0.0256 | 0.0152 | 0.0478 |
| `Te` | 13 | 0.0299 | 0.0069 | 0.0270 | 0.0222 | 0.0475 |
| `phi` | 13 | 0.0168 | 0.0037 | 0.0173 | 0.0117 | 0.0244 |

### ne

[![unet_operator_v2 interp ne median](../publication_by_field/unet_operator_v2/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/unet_operator_v2/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0172 | [PNG](../publication_by_field/unet_operator_v2/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/unet_operator_v2/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0168 | [PNG](../publication_by_field/unet_operator_v2/ne/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unet_operator_v2/ne/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0176 | [PNG](../publication_by_field/unet_operator_v2/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unet_operator_v2/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0375 | [PNG](../publication_by_field/unet_operator_v2/ne/interp/p75_case_td016_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/unet_operator_v2/ne/interp/p75_case_td016_pp0_1_gamma_007__steady_ne.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0577 | [PNG](../publication_by_field/unet_operator_v2/ne/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/unet_operator_v2/ne/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ne.pdf) |

### ni

[![unet_operator_v2 interp ni median](../publication_by_field/unet_operator_v2/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/unet_operator_v2/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0152 | [PNG](../publication_by_field/unet_operator_v2/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/unet_operator_v2/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0168 | [PNG](../publication_by_field/unet_operator_v2/ni/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unet_operator_v2/ni/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0184 | [PNG](../publication_by_field/unet_operator_v2/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unet_operator_v2/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0370 | [PNG](../publication_by_field/unet_operator_v2/ni/interp/p75_case_td016_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/unet_operator_v2/ni/interp/p75_case_td016_pp0_1_gamma_007__steady_ni.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0478 | [PNG](../publication_by_field/unet_operator_v2/ni/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/unet_operator_v2/ni/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ni.pdf) |

### Te

[![unet_operator_v2 interp Te median](../publication_by_field/unet_operator_v2/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/unet_operator_v2/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0222 | [PNG](../publication_by_field/unet_operator_v2/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/unet_operator_v2/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0340 | [PNG](../publication_by_field/unet_operator_v2/Te/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unet_operator_v2/Te/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0475 | [PNG](../publication_by_field/unet_operator_v2/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unet_operator_v2/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0328 | [PNG](../publication_by_field/unet_operator_v2/Te/interp/p75_case_td016_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/unet_operator_v2/Te/interp/p75_case_td016_pp0_1_gamma_007__steady_Te.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0262 | [PNG](../publication_by_field/unet_operator_v2/Te/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/unet_operator_v2/Te/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_Te.pdf) |

### phi

[![unet_operator_v2 interp phi median](../publication_by_field/unet_operator_v2/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/unet_operator_v2/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0117 | [PNG](../publication_by_field/unet_operator_v2/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/unet_operator_v2/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0139 | [PNG](../publication_by_field/unet_operator_v2/phi/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unet_operator_v2/phi/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0167 | [PNG](../publication_by_field/unet_operator_v2/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unet_operator_v2/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0173 | [PNG](../publication_by_field/unet_operator_v2/phi/interp/p75_case_td016_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/unet_operator_v2/phi/interp/p75_case_td016_pp0_1_gamma_007__steady_phi.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0244 | [PNG](../publication_by_field/unet_operator_v2/phi/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/unet_operator_v2/phi/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.6474 | 0.0437 | 0.6518 | 0.5666 | 0.6985 |
| `ni` | 24 | 0.6408 | 0.0449 | 0.6457 | 0.5575 | 0.6919 |
| `Te` | 24 | 0.7226 | 0.0477 | 0.7171 | 0.6448 | 0.7834 |
| `phi` | 24 | 0.6266 | 0.0390 | 0.6283 | 0.5549 | 0.6878 |

### ne

[![unet_operator_v2 extrap ne median](../publication_by_field/unet_operator_v2/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)](../publication_by_field/unet_operator_v2/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5838 | [PNG](../publication_by_field/unet_operator_v2/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unet_operator_v2/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.6456 | [PNG](../publication_by_field/unet_operator_v2/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/unet_operator_v2/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6465 | [PNG](../publication_by_field/unet_operator_v2/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/unet_operator_v2/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.6900 | [PNG](../publication_by_field/unet_operator_v2/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unet_operator_v2/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6985 | [PNG](../publication_by_field/unet_operator_v2/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unet_operator_v2/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![unet_operator_v2 extrap ni median](../publication_by_field/unet_operator_v2/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)](../publication_by_field/unet_operator_v2/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5746 | [PNG](../publication_by_field/unet_operator_v2/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unet_operator_v2/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.6394 | [PNG](../publication_by_field/unet_operator_v2/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/unet_operator_v2/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6384 | [PNG](../publication_by_field/unet_operator_v2/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/unet_operator_v2/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.6866 | [PNG](../publication_by_field/unet_operator_v2/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unet_operator_v2/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6919 | [PNG](../publication_by_field/unet_operator_v2/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unet_operator_v2/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![unet_operator_v2 extrap Te median](../publication_by_field/unet_operator_v2/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)](../publication_by_field/unet_operator_v2/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6453 | [PNG](../publication_by_field/unet_operator_v2/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unet_operator_v2/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7053 | [PNG](../publication_by_field/unet_operator_v2/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/unet_operator_v2/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.7191 | [PNG](../publication_by_field/unet_operator_v2/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/unet_operator_v2/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7712 | [PNG](../publication_by_field/unet_operator_v2/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unet_operator_v2/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7834 | [PNG](../publication_by_field/unet_operator_v2/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unet_operator_v2/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![unet_operator_v2 extrap phi median](../publication_by_field/unet_operator_v2/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)](../publication_by_field/unet_operator_v2/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5561 | [PNG](../publication_by_field/unet_operator_v2/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unet_operator_v2/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.5950 | [PNG](../publication_by_field/unet_operator_v2/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/unet_operator_v2/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6439 | [PNG](../publication_by_field/unet_operator_v2/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/unet_operator_v2/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.6437 | [PNG](../publication_by_field/unet_operator_v2/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unet_operator_v2/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6878 | [PNG](../publication_by_field/unet_operator_v2/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unet_operator_v2/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |

