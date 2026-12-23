# unet: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/unet`
- extrap validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/unet`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0892 | 0.0363 | 0.0853 | 0.0444 | 0.1418 |
| `ni` | 13 | 0.0863 | 0.0353 | 0.0784 | 0.0448 | 0.1389 |
| `Te` | 13 | 0.0558 | 0.0139 | 0.0504 | 0.0375 | 0.0851 |
| `phi` | 13 | 0.0441 | 0.0085 | 0.0438 | 0.0327 | 0.0640 |

### ne

[![unet interp ne median](../publication_by_field/unet/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png)](../publication_by_field/unet/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0499 | [PNG](../publication_by_field/unet/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/unet/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0444 | [PNG](../publication_by_field/unet/ne/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unet/ne/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0853 | [PNG](../publication_by_field/unet/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unet/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.1191 | [PNG](../publication_by_field/unet/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unet/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.1394 | [PNG](../publication_by_field/unet/ne/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unet/ne/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ne.pdf) |

### ni

[![unet interp ni median](../publication_by_field/unet/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png)](../publication_by_field/unet/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0470 | [PNG](../publication_by_field/unet/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/unet/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0448 | [PNG](../publication_by_field/unet/ni/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unet/ni/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0784 | [PNG](../publication_by_field/unet/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unet/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.1179 | [PNG](../publication_by_field/unet/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unet/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.1389 | [PNG](../publication_by_field/unet/ni/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unet/ni/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ni.pdf) |

### Te

[![unet interp Te median](../publication_by_field/unet/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png)](../publication_by_field/unet/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0375 | [PNG](../publication_by_field/unet/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/unet/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0851 | [PNG](../publication_by_field/unet/Te/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unet/Te/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0482 | [PNG](../publication_by_field/unet/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unet/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0616 | [PNG](../publication_by_field/unet/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unet/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0662 | [PNG](../publication_by_field/unet/Te/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unet/Te/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_Te.pdf) |

### phi

[![unet interp phi median](../publication_by_field/unet/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png)](../publication_by_field/unet/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0333 | [PNG](../publication_by_field/unet/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/unet/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0327 | [PNG](../publication_by_field/unet/phi/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unet/phi/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0473 | [PNG](../publication_by_field/unet/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unet/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0501 | [PNG](../publication_by_field/unet/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unet/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0465 | [PNG](../publication_by_field/unet/phi/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unet/phi/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.5398 | 0.0378 | 0.5465 | 0.4682 | 0.5905 |
| `ni` | 24 | 0.5351 | 0.0407 | 0.5420 | 0.4583 | 0.5882 |
| `Te` | 24 | 0.7321 | 0.0414 | 0.7290 | 0.6583 | 0.7804 |
| `phi` | 24 | 0.6289 | 0.0309 | 0.6319 | 0.5694 | 0.6742 |

### ne

[![unet extrap ne median](../publication_by_field/unet/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)](../publication_by_field/unet/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.4883 | [PNG](../publication_by_field/unet/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unet/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.pdf) |
| p25 | `case_td016_precomputed_saved_0000__steady` | 0.5322 | [PNG](../publication_by_field/unet/ne/extrap/p25_case_td016_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/unet/ne/extrap/p25_case_td016_precomputed_saved_0000__steady_ne.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.5462 | [PNG](../publication_by_field/unet/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/unet/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.5681 | [PNG](../publication_by_field/unet/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unet/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.5905 | [PNG](../publication_by_field/unet/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unet/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![unet extrap ni median](../publication_by_field/unet/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)](../publication_by_field/unet/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.4801 | [PNG](../publication_by_field/unet/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unet/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.pdf) |
| p25 | `case_td016_precomputed_saved_0000__steady` | 0.5269 | [PNG](../publication_by_field/unet/ni/extrap/p25_case_td016_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/unet/ni/extrap/p25_case_td016_precomputed_saved_0000__steady_ni.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.5407 | [PNG](../publication_by_field/unet/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/unet/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.5675 | [PNG](../publication_by_field/unet/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unet/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.5882 | [PNG](../publication_by_field/unet/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unet/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![unet extrap Te median](../publication_by_field/unet/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)](../publication_by_field/unet/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6592 | [PNG](../publication_by_field/unet/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unet/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.pdf) |
| p25 | `case_td016_precomputed_saved_0000__steady` | 0.7195 | [PNG](../publication_by_field/unet/Te/extrap/p25_case_td016_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/unet/Te/extrap/p25_case_td016_precomputed_saved_0000__steady_Te.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.7393 | [PNG](../publication_by_field/unet/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/unet/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7748 | [PNG](../publication_by_field/unet/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unet/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7798 | [PNG](../publication_by_field/unet/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unet/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![unet extrap phi median](../publication_by_field/unet/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)](../publication_by_field/unet/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5706 | [PNG](../publication_by_field/unet/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unet/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.pdf) |
| p25 | `case_td016_precomputed_saved_0000__steady` | 0.6185 | [PNG](../publication_by_field/unet/phi/extrap/p25_case_td016_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/unet/phi/extrap/p25_case_td016_precomputed_saved_0000__steady_phi.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6536 | [PNG](../publication_by_field/unet/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/unet/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.6401 | [PNG](../publication_by_field/unet/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unet/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6723 | [PNG](../publication_by_field/unet/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unet/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |

