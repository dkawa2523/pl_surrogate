# coord_mlp_fourier: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/coord_mlp_fourier`
- extrap validation winner, seed 413 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_413/n78/coord_mlp_fourier`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0502 | 0.0113 | 0.0523 | 0.0344 | 0.0700 |
| `ni` | 13 | 0.0493 | 0.0126 | 0.0515 | 0.0330 | 0.0719 |
| `Te` | 13 | 0.0546 | 0.0136 | 0.0492 | 0.0377 | 0.0803 |
| `phi` | 13 | 0.0395 | 0.0050 | 0.0386 | 0.0291 | 0.0486 |

### ne

[![coord_mlp_fourier interp ne median](../publication_by_field/coord_mlp_fourier/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png)](../publication_by_field/coord_mlp_fourier/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0344 | [PNG](../publication_by_field/coord_mlp_fourier/ne/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_fourier/ne/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_ne.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0396 | [PNG](../publication_by_field/coord_mlp_fourier/ne/interp/p25_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_fourier/ne/interp/p25_case_td003_pp0_3_gamma_004__steady_ne.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0558 | [PNG](../publication_by_field/coord_mlp_fourier/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_fourier/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0584 | [PNG](../publication_by_field/coord_mlp_fourier/ne/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_fourier/ne/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0631 | [PNG](../publication_by_field/coord_mlp_fourier/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_fourier/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.pdf) |

### ni

[![coord_mlp_fourier interp ni median](../publication_by_field/coord_mlp_fourier/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png)](../publication_by_field/coord_mlp_fourier/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0330 | [PNG](../publication_by_field/coord_mlp_fourier/ni/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_fourier/ni/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_ni.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0375 | [PNG](../publication_by_field/coord_mlp_fourier/ni/interp/p25_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_fourier/ni/interp/p25_case_td003_pp0_3_gamma_004__steady_ni.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0525 | [PNG](../publication_by_field/coord_mlp_fourier/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_fourier/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0576 | [PNG](../publication_by_field/coord_mlp_fourier/ni/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_fourier/ni/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0648 | [PNG](../publication_by_field/coord_mlp_fourier/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_fourier/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.pdf) |

### Te

[![coord_mlp_fourier interp Te median](../publication_by_field/coord_mlp_fourier/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png)](../publication_by_field/coord_mlp_fourier/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0377 | [PNG](../publication_by_field/coord_mlp_fourier/Te/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_fourier/Te/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_Te.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0445 | [PNG](../publication_by_field/coord_mlp_fourier/Te/interp/p25_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_fourier/Te/interp/p25_case_td003_pp0_3_gamma_004__steady_Te.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0438 | [PNG](../publication_by_field/coord_mlp_fourier/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_fourier/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0652 | [PNG](../publication_by_field/coord_mlp_fourier/Te/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_fourier/Te/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0803 | [PNG](../publication_by_field/coord_mlp_fourier/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_fourier/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.pdf) |

### phi

[![coord_mlp_fourier interp phi median](../publication_by_field/coord_mlp_fourier/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png)](../publication_by_field/coord_mlp_fourier/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0291 | [PNG](../publication_by_field/coord_mlp_fourier/phi/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_fourier/phi/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_phi.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0367 | [PNG](../publication_by_field/coord_mlp_fourier/phi/interp/p25_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_fourier/phi/interp/p25_case_td003_pp0_3_gamma_004__steady_phi.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0385 | [PNG](../publication_by_field/coord_mlp_fourier/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_fourier/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0428 | [PNG](../publication_by_field/coord_mlp_fourier/phi/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_fourier/phi/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0439 | [PNG](../publication_by_field/coord_mlp_fourier/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_fourier/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7328 | 0.0060 | 0.7322 | 0.7189 | 0.7462 |
| `ni` | 24 | 0.7293 | 0.0065 | 0.7304 | 0.7134 | 0.7421 |
| `Te` | 24 | 0.6947 | 0.0360 | 0.6873 | 0.6328 | 0.7427 |
| `phi` | 24 | 0.5714 | 0.0252 | 0.5816 | 0.5250 | 0.6038 |

### ne

[![coord_mlp_fourier extrap ne median](../publication_by_field/coord_mlp_fourier/ne/extrap/median_case_td030_pp0_5_gamma_007__steady_ne.png)](../publication_by_field/coord_mlp_fourier/ne/extrap/median_case_td030_pp0_5_gamma_007__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.7189 | [PNG](../publication_by_field/coord_mlp_fourier/ne/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_fourier/ne/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td016_pp0_5_gamma_007__steady` | 0.7305 | [PNG](../publication_by_field/coord_mlp_fourier/ne/extrap/p25_case_td016_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_fourier/ne/extrap/p25_case_td016_pp0_5_gamma_007__steady_ne.pdf) |
| median | `case_td030_pp0_5_gamma_007__steady` | 0.7389 | [PNG](../publication_by_field/coord_mlp_fourier/ne/extrap/median_case_td030_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_fourier/ne/extrap/median_case_td030_pp0_5_gamma_007__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7324 | [PNG](../publication_by_field/coord_mlp_fourier/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_fourier/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7381 | [PNG](../publication_by_field/coord_mlp_fourier/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_fourier/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![coord_mlp_fourier extrap ni median](../publication_by_field/coord_mlp_fourier/ni/extrap/median_case_td030_pp0_5_gamma_007__steady_ni.png)](../publication_by_field/coord_mlp_fourier/ni/extrap/median_case_td030_pp0_5_gamma_007__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.7134 | [PNG](../publication_by_field/coord_mlp_fourier/ni/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_fourier/ni/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td016_pp0_5_gamma_007__steady` | 0.7272 | [PNG](../publication_by_field/coord_mlp_fourier/ni/extrap/p25_case_td016_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_fourier/ni/extrap/p25_case_td016_pp0_5_gamma_007__steady_ni.pdf) |
| median | `case_td030_pp0_5_gamma_007__steady` | 0.7348 | [PNG](../publication_by_field/coord_mlp_fourier/ni/extrap/median_case_td030_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_fourier/ni/extrap/median_case_td030_pp0_5_gamma_007__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7308 | [PNG](../publication_by_field/coord_mlp_fourier/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_fourier/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7359 | [PNG](../publication_by_field/coord_mlp_fourier/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_fourier/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![coord_mlp_fourier extrap Te median](../publication_by_field/coord_mlp_fourier/Te/extrap/median_case_td030_pp0_5_gamma_007__steady_Te.png)](../publication_by_field/coord_mlp_fourier/Te/extrap/median_case_td030_pp0_5_gamma_007__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.6328 | [PNG](../publication_by_field/coord_mlp_fourier/Te/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_fourier/Te/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td016_pp0_5_gamma_007__steady` | 0.6786 | [PNG](../publication_by_field/coord_mlp_fourier/Te/extrap/p25_case_td016_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_fourier/Te/extrap/p25_case_td016_pp0_5_gamma_007__steady_Te.pdf) |
| median | `case_td030_pp0_5_gamma_007__steady` | 0.6898 | [PNG](../publication_by_field/coord_mlp_fourier/Te/extrap/median_case_td030_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_fourier/Te/extrap/median_case_td030_pp0_5_gamma_007__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7372 | [PNG](../publication_by_field/coord_mlp_fourier/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_fourier/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7315 | [PNG](../publication_by_field/coord_mlp_fourier/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_fourier/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![coord_mlp_fourier extrap phi median](../publication_by_field/coord_mlp_fourier/phi/extrap/median_case_td030_pp0_5_gamma_007__steady_phi.png)](../publication_by_field/coord_mlp_fourier/phi/extrap/median_case_td030_pp0_5_gamma_007__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.5250 | [PNG](../publication_by_field/coord_mlp_fourier/phi/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_fourier/phi/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td016_pp0_5_gamma_007__steady` | 0.5533 | [PNG](../publication_by_field/coord_mlp_fourier/phi/extrap/p25_case_td016_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_fourier/phi/extrap/p25_case_td016_pp0_5_gamma_007__steady_phi.pdf) |
| median | `case_td030_pp0_5_gamma_007__steady` | 0.5834 | [PNG](../publication_by_field/coord_mlp_fourier/phi/extrap/median_case_td030_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_fourier/phi/extrap/median_case_td030_pp0_5_gamma_007__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.5826 | [PNG](../publication_by_field/coord_mlp_fourier/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_fourier/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6038 | [PNG](../publication_by_field/coord_mlp_fourier/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_fourier/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |

