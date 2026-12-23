# geom_deeponet_siren: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/geom_deeponet_siren`
- extrap validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/geom_deeponet_siren`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.2754 | 0.0165 | 0.2709 | 0.2543 | 0.3039 |
| `ni` | 13 | 0.2627 | 0.0197 | 0.2535 | 0.2430 | 0.3063 |
| `Te` | 13 | 0.3109 | 0.0942 | 0.2941 | 0.1916 | 0.4674 |
| `phi` | 13 | 0.2505 | 0.0282 | 0.2460 | 0.2122 | 0.2999 |

### ne

[![geom_deeponet_siren interp ne median](../publication_by_field/geom_deeponet_siren/ne/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_ne.png)](../publication_by_field/geom_deeponet_siren/ne/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pp0_1_gamma_007__steady` | 0.2624 | [PNG](../publication_by_field/geom_deeponet_siren/ne/interp/best_case_td016_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_siren/ne/interp/best_case_td016_pp0_1_gamma_007__steady_ne.pdf) |
| p25 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.2955 | [PNG](../publication_by_field/geom_deeponet_siren/ne/interp/p25_case_td003_pa200_pp0_1_gamma_010__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_siren/ne/interp/p25_case_td003_pa200_pp0_1_gamma_010__steady_ne.pdf) |
| median | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.2543 | [PNG](../publication_by_field/geom_deeponet_siren/ne/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_siren/ne/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.2572 | [PNG](../publication_by_field/geom_deeponet_siren/ne/interp/p75_case_td016_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_siren/ne/interp/p75_case_td016_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.2913 | [PNG](../publication_by_field/geom_deeponet_siren/ne/interp/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_siren/ne/interp/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![geom_deeponet_siren interp ni median](../publication_by_field/geom_deeponet_siren/ni/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_ni.png)](../publication_by_field/geom_deeponet_siren/ni/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pp0_1_gamma_007__steady` | 0.2464 | [PNG](../publication_by_field/geom_deeponet_siren/ni/interp/best_case_td016_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_siren/ni/interp/best_case_td016_pp0_1_gamma_007__steady_ni.pdf) |
| p25 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.2784 | [PNG](../publication_by_field/geom_deeponet_siren/ni/interp/p25_case_td003_pa200_pp0_1_gamma_010__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_siren/ni/interp/p25_case_td003_pa200_pp0_1_gamma_010__steady_ni.pdf) |
| median | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.2430 | [PNG](../publication_by_field/geom_deeponet_siren/ni/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_siren/ni/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.2468 | [PNG](../publication_by_field/geom_deeponet_siren/ni/interp/p75_case_td016_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_siren/ni/interp/p75_case_td016_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.2832 | [PNG](../publication_by_field/geom_deeponet_siren/ni/interp/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_siren/ni/interp/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![geom_deeponet_siren interp Te median](../publication_by_field/geom_deeponet_siren/Te/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_Te.png)](../publication_by_field/geom_deeponet_siren/Te/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pp0_1_gamma_007__steady` | 0.1916 | [PNG](../publication_by_field/geom_deeponet_siren/Te/interp/best_case_td016_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_siren/Te/interp/best_case_td016_pp0_1_gamma_007__steady_Te.pdf) |
| p25 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.2209 | [PNG](../publication_by_field/geom_deeponet_siren/Te/interp/p25_case_td003_pa200_pp0_1_gamma_010__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_siren/Te/interp/p25_case_td003_pa200_pp0_1_gamma_010__steady_Te.pdf) |
| median | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.3560 | [PNG](../publication_by_field/geom_deeponet_siren/Te/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_siren/Te/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.4202 | [PNG](../publication_by_field/geom_deeponet_siren/Te/interp/p75_case_td016_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_siren/Te/interp/p75_case_td016_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.4674 | [PNG](../publication_by_field/geom_deeponet_siren/Te/interp/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_siren/Te/interp/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![geom_deeponet_siren interp phi median](../publication_by_field/geom_deeponet_siren/phi/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_phi.png)](../publication_by_field/geom_deeponet_siren/phi/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pp0_1_gamma_007__steady` | 0.2122 | [PNG](../publication_by_field/geom_deeponet_siren/phi/interp/best_case_td016_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_siren/phi/interp/best_case_td016_pp0_1_gamma_007__steady_phi.pdf) |
| p25 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.2314 | [PNG](../publication_by_field/geom_deeponet_siren/phi/interp/p25_case_td003_pa200_pp0_1_gamma_010__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_siren/phi/interp/p25_case_td003_pa200_pp0_1_gamma_010__steady_phi.pdf) |
| median | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.2326 | [PNG](../publication_by_field/geom_deeponet_siren/phi/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_siren/phi/interp/median_case_td016_pa200_pp0_3_gamma_010__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.2511 | [PNG](../publication_by_field/geom_deeponet_siren/phi/interp/p75_case_td016_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_siren/phi/interp/p75_case_td016_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.2907 | [PNG](../publication_by_field/geom_deeponet_siren/phi/interp/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_siren/phi/interp/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7430 | 0.0139 | 0.7488 | 0.7170 | 0.7567 |
| `ni` | 24 | 0.7373 | 0.0145 | 0.7437 | 0.7113 | 0.7513 |
| `Te` | 24 | 0.7908 | 0.0360 | 0.7943 | 0.7221 | 0.8410 |
| `phi` | 24 | 0.6550 | 0.0231 | 0.6556 | 0.6144 | 0.6949 |

### ne

[![geom_deeponet_siren extrap ne median](../publication_by_field/geom_deeponet_siren/ne/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_ne.png)](../publication_by_field/geom_deeponet_siren/ne/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.7215 | [PNG](../publication_by_field/geom_deeponet_siren/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_siren/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7488 | [PNG](../publication_by_field/geom_deeponet_siren/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_siren/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7456 | [PNG](../publication_by_field/geom_deeponet_siren/ne/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_siren/ne/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.7491 | [PNG](../publication_by_field/geom_deeponet_siren/ne/extrap/p75_case_td016_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_siren/ne/extrap/p75_case_td016_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7567 | [PNG](../publication_by_field/geom_deeponet_siren/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_siren/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![geom_deeponet_siren extrap ni median](../publication_by_field/geom_deeponet_siren/ni/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_ni.png)](../publication_by_field/geom_deeponet_siren/ni/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.7153 | [PNG](../publication_by_field/geom_deeponet_siren/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_siren/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7438 | [PNG](../publication_by_field/geom_deeponet_siren/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_siren/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7402 | [PNG](../publication_by_field/geom_deeponet_siren/ni/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_siren/ni/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.7435 | [PNG](../publication_by_field/geom_deeponet_siren/ni/extrap/p75_case_td016_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_siren/ni/extrap/p75_case_td016_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7513 | [PNG](../publication_by_field/geom_deeponet_siren/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_siren/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![geom_deeponet_siren extrap Te median](../publication_by_field/geom_deeponet_siren/Te/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_Te.png)](../publication_by_field/geom_deeponet_siren/Te/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.7221 | [PNG](../publication_by_field/geom_deeponet_siren/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_siren/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7724 | [PNG](../publication_by_field/geom_deeponet_siren/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_siren/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.8124 | [PNG](../publication_by_field/geom_deeponet_siren/Te/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_siren/Te/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.8232 | [PNG](../publication_by_field/geom_deeponet_siren/Te/extrap/p75_case_td016_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_siren/Te/extrap/p75_case_td016_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.8410 | [PNG](../publication_by_field/geom_deeponet_siren/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_siren/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![geom_deeponet_siren extrap phi median](../publication_by_field/geom_deeponet_siren/phi/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_phi.png)](../publication_by_field/geom_deeponet_siren/phi/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6148 | [PNG](../publication_by_field/geom_deeponet_siren/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_siren/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.6396 | [PNG](../publication_by_field/geom_deeponet_siren/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_siren/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.6565 | [PNG](../publication_by_field/geom_deeponet_siren/phi/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_siren/phi/extrap/median_case_td003_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.6607 | [PNG](../publication_by_field/geom_deeponet_siren/phi/extrap/p75_case_td016_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_siren/phi/extrap/p75_case_td016_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6942 | [PNG](../publication_by_field/geom_deeponet_siren/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_siren/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |

