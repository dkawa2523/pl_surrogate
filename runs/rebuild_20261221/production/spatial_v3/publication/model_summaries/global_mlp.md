# global_mlp: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 413 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/spatial_v3/seed_413/n78/global_mlp`
- extrap validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/spatial_v3/seed_411/n78/global_mlp`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.3724 | 0.3524 | 0.2158 | 0.0585 | 1.0130 |
| `ni` | 13 | 0.3662 | 0.3458 | 0.2141 | 0.0570 | 0.9960 |
| `Te` | 13 | 0.3765 | 0.3258 | 0.2349 | 0.1120 | 1.2605 |
| `phi` | 13 | 0.1911 | 0.1471 | 0.1258 | 0.0666 | 0.5951 |

### ne

[![global_mlp interp ne median](../publication_by_field/global_mlp/ne/interp/median_case_td003_pp0_3_gamma_004__steady_ne.png)](../publication_by_field/global_mlp/ne/interp/median_case_td003_pp0_3_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0585 | [PNG](../publication_by_field/global_mlp/ne/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.1303 | [PNG](../publication_by_field/global_mlp/ne/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td003_pp0_3_gamma_004__steady` | 0.2158 | [PNG](../publication_by_field/global_mlp/ne/interp/median_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/interp/median_case_td003_pp0_3_gamma_004__steady_ne.pdf) |
| p75 | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.4407 | [PNG](../publication_by_field/global_mlp/ne/interp/p75_case_td030_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/interp/p75_case_td030_pa200_pp0_1_gamma_004__steady_ne.pdf) |
| worst | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.9584 | [PNG](../publication_by_field/global_mlp/ne/interp/worst_case_td016_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/interp/worst_case_td016_pa200_pp0_1_gamma_004__steady_ne.pdf) |

### ni

[![global_mlp interp ni median](../publication_by_field/global_mlp/ni/interp/median_case_td003_pp0_3_gamma_004__steady_ni.png)](../publication_by_field/global_mlp/ni/interp/median_case_td003_pp0_3_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0570 | [PNG](../publication_by_field/global_mlp/ni/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.1293 | [PNG](../publication_by_field/global_mlp/ni/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td003_pp0_3_gamma_004__steady` | 0.2141 | [PNG](../publication_by_field/global_mlp/ni/interp/median_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/interp/median_case_td003_pp0_3_gamma_004__steady_ni.pdf) |
| p75 | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.4377 | [PNG](../publication_by_field/global_mlp/ni/interp/p75_case_td030_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/interp/p75_case_td030_pa200_pp0_1_gamma_004__steady_ni.pdf) |
| worst | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.9439 | [PNG](../publication_by_field/global_mlp/ni/interp/worst_case_td016_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/interp/worst_case_td016_pa200_pp0_1_gamma_004__steady_ni.pdf) |

### Te

[![global_mlp interp Te median](../publication_by_field/global_mlp/Te/interp/median_case_td003_pp0_3_gamma_004__steady_Te.png)](../publication_by_field/global_mlp/Te/interp/median_case_td003_pp0_3_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.1376 | [PNG](../publication_by_field/global_mlp/Te/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.1526 | [PNG](../publication_by_field/global_mlp/Te/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td003_pp0_3_gamma_004__steady` | 0.2096 | [PNG](../publication_by_field/global_mlp/Te/interp/median_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/interp/median_case_td003_pp0_3_gamma_004__steady_Te.pdf) |
| p75 | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.4808 | [PNG](../publication_by_field/global_mlp/Te/interp/p75_case_td030_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/interp/p75_case_td030_pa200_pp0_1_gamma_004__steady_Te.pdf) |
| worst | `case_td016_pa200_pp0_1_gamma_004__steady` | 1.2605 | [PNG](../publication_by_field/global_mlp/Te/interp/worst_case_td016_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/interp/worst_case_td016_pa200_pp0_1_gamma_004__steady_Te.pdf) |

### phi

[![global_mlp interp phi median](../publication_by_field/global_mlp/phi/interp/median_case_td003_pp0_3_gamma_004__steady_phi.png)](../publication_by_field/global_mlp/phi/interp/median_case_td003_pp0_3_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.1074 | [PNG](../publication_by_field/global_mlp/phi/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.1062 | [PNG](../publication_by_field/global_mlp/phi/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/interp/p25_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td003_pp0_3_gamma_004__steady` | 0.1173 | [PNG](../publication_by_field/global_mlp/phi/interp/median_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/interp/median_case_td003_pp0_3_gamma_004__steady_phi.pdf) |
| p75 | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.1121 | [PNG](../publication_by_field/global_mlp/phi/interp/p75_case_td030_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/interp/p75_case_td030_pa200_pp0_1_gamma_004__steady_phi.pdf) |
| worst | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.5951 | [PNG](../publication_by_field/global_mlp/phi/interp/worst_case_td016_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/interp/worst_case_td016_pa200_pp0_1_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.6473 | 0.0551 | 0.6642 | 0.5198 | 0.7086 |
| `ni` | 24 | 0.6442 | 0.0558 | 0.6609 | 0.5161 | 0.7069 |
| `Te` | 24 | 0.7264 | 0.0445 | 0.7208 | 0.6470 | 0.8222 |
| `phi` | 24 | 0.6384 | 0.0446 | 0.6283 | 0.5634 | 0.7423 |

### ne

[![global_mlp extrap ne median](../publication_by_field/global_mlp/ne/extrap/median_case_td003_pp0_5_gamma_007__steady_ne.png)](../publication_by_field/global_mlp/ne/extrap/median_case_td003_pp0_5_gamma_007__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa050_pp0_5_gamma_010__steady` | 0.5198 | [PNG](../publication_by_field/global_mlp/ne/extrap/best_case_td030_pa050_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/extrap/best_case_td030_pa050_pp0_5_gamma_010__steady_ne.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.5847 | [PNG](../publication_by_field/global_mlp/ne/extrap/p25_case_td030_pa050_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/extrap/p25_case_td030_pa050_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.6677 | [PNG](../publication_by_field/global_mlp/ne/extrap/median_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/extrap/median_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p75 | `case_td003_precomputed_saved_0000__steady` | 0.6786 | [PNG](../publication_by_field/global_mlp/ne/extrap/p75_case_td003_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/extrap/p75_case_td003_precomputed_saved_0000__steady_ne.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.6748 | [PNG](../publication_by_field/global_mlp/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ne.pdf) |

### ni

[![global_mlp extrap ni median](../publication_by_field/global_mlp/ni/extrap/median_case_td003_pp0_5_gamma_007__steady_ni.png)](../publication_by_field/global_mlp/ni/extrap/median_case_td003_pp0_5_gamma_007__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa050_pp0_5_gamma_010__steady` | 0.5162 | [PNG](../publication_by_field/global_mlp/ni/extrap/best_case_td030_pa050_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/extrap/best_case_td030_pa050_pp0_5_gamma_010__steady_ni.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.5799 | [PNG](../publication_by_field/global_mlp/ni/extrap/p25_case_td030_pa050_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/extrap/p25_case_td030_pa050_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.6643 | [PNG](../publication_by_field/global_mlp/ni/extrap/median_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/extrap/median_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p75 | `case_td003_precomputed_saved_0000__steady` | 0.6749 | [PNG](../publication_by_field/global_mlp/ni/extrap/p75_case_td003_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/extrap/p75_case_td003_precomputed_saved_0000__steady_ni.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.6718 | [PNG](../publication_by_field/global_mlp/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ni.pdf) |

### Te

[![global_mlp extrap Te median](../publication_by_field/global_mlp/Te/extrap/median_case_td003_pp0_5_gamma_007__steady_Te.png)](../publication_by_field/global_mlp/Te/extrap/median_case_td003_pp0_5_gamma_007__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa050_pp0_5_gamma_010__steady` | 0.6470 | [PNG](../publication_by_field/global_mlp/Te/extrap/best_case_td030_pa050_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/extrap/best_case_td030_pa050_pp0_5_gamma_010__steady_Te.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.7210 | [PNG](../publication_by_field/global_mlp/Te/extrap/p25_case_td030_pa050_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/extrap/p25_case_td030_pa050_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.7207 | [PNG](../publication_by_field/global_mlp/Te/extrap/median_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/extrap/median_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p75 | `case_td003_precomputed_saved_0000__steady` | 0.7436 | [PNG](../publication_by_field/global_mlp/Te/extrap/p75_case_td003_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/extrap/p75_case_td003_precomputed_saved_0000__steady_Te.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.8222 | [PNG](../publication_by_field/global_mlp/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_Te.pdf) |

### phi

[![global_mlp extrap phi median](../publication_by_field/global_mlp/phi/extrap/median_case_td003_pp0_5_gamma_007__steady_phi.png)](../publication_by_field/global_mlp/phi/extrap/median_case_td003_pp0_5_gamma_007__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa050_pp0_5_gamma_010__steady` | 0.5820 | [PNG](../publication_by_field/global_mlp/phi/extrap/best_case_td030_pa050_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/extrap/best_case_td030_pa050_pp0_5_gamma_010__steady_phi.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.6563 | [PNG](../publication_by_field/global_mlp/phi/extrap/p25_case_td030_pa050_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/extrap/p25_case_td030_pa050_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.6362 | [PNG](../publication_by_field/global_mlp/phi/extrap/median_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/extrap/median_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p75 | `case_td003_precomputed_saved_0000__steady` | 0.6655 | [PNG](../publication_by_field/global_mlp/phi/extrap/p75_case_td003_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/extrap/p75_case_td003_precomputed_saved_0000__steady_phi.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7423 | [PNG](../publication_by_field/global_mlp/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_phi.pdf) |

