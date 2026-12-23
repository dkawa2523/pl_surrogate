# deeponet_plasma: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 413 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_413/n78/deeponet_plasma`
- extrap validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/deeponet_plasma`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.1709 | 0.0988 | 0.1120 | 0.0887 | 0.3612 |
| `ni` | 13 | 0.1640 | 0.1004 | 0.1066 | 0.0836 | 0.3518 |
| `Te` | 13 | 0.2299 | 0.0482 | 0.2247 | 0.1445 | 0.2998 |
| `phi` | 13 | 0.1418 | 0.0367 | 0.1330 | 0.0793 | 0.2041 |

### ne

[![deeponet_plasma interp ne median](../publication_by_field/deeponet_plasma/ne/interp/median_case_td003_pp0_5_gamma_007__steady_ne.png)](../publication_by_field/deeponet_plasma/ne/interp/median_case_td003_pp0_5_gamma_007__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pp0_1_gamma_007__steady` | 0.1054 | [PNG](../publication_by_field/deeponet_plasma/ne/interp/best_case_td016_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/interp/best_case_td016_pp0_1_gamma_007__steady_ne.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0902 | [PNG](../publication_by_field/deeponet_plasma/ne/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.0992 | [PNG](../publication_by_field/deeponet_plasma/ne/interp/median_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/interp/median_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.1380 | [PNG](../publication_by_field/deeponet_plasma/ne/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.3087 | [PNG](../publication_by_field/deeponet_plasma/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.pdf) |

### ni

[![deeponet_plasma interp ni median](../publication_by_field/deeponet_plasma/ni/interp/median_case_td003_pp0_5_gamma_007__steady_ni.png)](../publication_by_field/deeponet_plasma/ni/interp/median_case_td003_pp0_5_gamma_007__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pp0_1_gamma_007__steady` | 0.0952 | [PNG](../publication_by_field/deeponet_plasma/ni/interp/best_case_td016_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/interp/best_case_td016_pp0_1_gamma_007__steady_ni.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0846 | [PNG](../publication_by_field/deeponet_plasma/ni/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.0892 | [PNG](../publication_by_field/deeponet_plasma/ni/interp/median_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/interp/median_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.1312 | [PNG](../publication_by_field/deeponet_plasma/ni/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.3120 | [PNG](../publication_by_field/deeponet_plasma/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.pdf) |

### Te

[![deeponet_plasma interp Te median](../publication_by_field/deeponet_plasma/Te/interp/median_case_td003_pp0_5_gamma_007__steady_Te.png)](../publication_by_field/deeponet_plasma/Te/interp/median_case_td003_pp0_5_gamma_007__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pp0_1_gamma_007__steady` | 0.1445 | [PNG](../publication_by_field/deeponet_plasma/Te/interp/best_case_td016_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/interp/best_case_td016_pp0_1_gamma_007__steady_Te.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.2509 | [PNG](../publication_by_field/deeponet_plasma/Te/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.2582 | [PNG](../publication_by_field/deeponet_plasma/Te/interp/median_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/interp/median_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.2884 | [PNG](../publication_by_field/deeponet_plasma/Te/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.2998 | [PNG](../publication_by_field/deeponet_plasma/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.pdf) |

### phi

[![deeponet_plasma interp phi median](../publication_by_field/deeponet_plasma/phi/interp/median_case_td003_pp0_5_gamma_007__steady_phi.png)](../publication_by_field/deeponet_plasma/phi/interp/median_case_td003_pp0_5_gamma_007__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pp0_1_gamma_007__steady` | 0.0793 | [PNG](../publication_by_field/deeponet_plasma/phi/interp/best_case_td016_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/interp/best_case_td016_pp0_1_gamma_007__steady_phi.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.1330 | [PNG](../publication_by_field/deeponet_plasma/phi/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.1960 | [PNG](../publication_by_field/deeponet_plasma/phi/interp/median_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/interp/median_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.1724 | [PNG](../publication_by_field/deeponet_plasma/phi/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.1534 | [PNG](../publication_by_field/deeponet_plasma/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.6978 | 0.0171 | 0.7051 | 0.6651 | 0.7162 |
| `ni` | 24 | 0.6782 | 0.0216 | 0.6864 | 0.6400 | 0.7025 |
| `Te` | 24 | 0.7188 | 0.0344 | 0.7172 | 0.6605 | 0.7643 |
| `phi` | 24 | 0.6499 | 0.0162 | 0.6504 | 0.6209 | 0.6790 |

### ne

[![deeponet_plasma extrap ne median](../publication_by_field/deeponet_plasma/ne/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ne.png)](../publication_by_field/deeponet_plasma/ne/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6740 | [PNG](../publication_by_field/deeponet_plasma/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.7070 | [PNG](../publication_by_field/deeponet_plasma/ne/extrap/p25_case_td003_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/extrap/p25_case_td003_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.6975 | [PNG](../publication_by_field/deeponet_plasma/ne/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ne.pdf) |
| p75 | `case_td030_precomputed_saved_0000__steady` | 0.7114 | [PNG](../publication_by_field/deeponet_plasma/ne/extrap/p75_case_td030_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/extrap/p75_case_td030_precomputed_saved_0000__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7162 | [PNG](../publication_by_field/deeponet_plasma/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/deeponet_plasma/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![deeponet_plasma extrap ni median](../publication_by_field/deeponet_plasma/ni/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ni.png)](../publication_by_field/deeponet_plasma/ni/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6426 | [PNG](../publication_by_field/deeponet_plasma/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.6840 | [PNG](../publication_by_field/deeponet_plasma/ni/extrap/p25_case_td003_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/extrap/p25_case_td003_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.6827 | [PNG](../publication_by_field/deeponet_plasma/ni/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ni.pdf) |
| p75 | `case_td030_precomputed_saved_0000__steady` | 0.6944 | [PNG](../publication_by_field/deeponet_plasma/ni/extrap/p75_case_td030_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/extrap/p75_case_td030_precomputed_saved_0000__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7025 | [PNG](../publication_by_field/deeponet_plasma/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/deeponet_plasma/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![deeponet_plasma extrap Te median](../publication_by_field/deeponet_plasma/Te/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_Te.png)](../publication_by_field/deeponet_plasma/Te/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6605 | [PNG](../publication_by_field/deeponet_plasma/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.7105 | [PNG](../publication_by_field/deeponet_plasma/Te/extrap/p25_case_td003_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/extrap/p25_case_td003_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.7485 | [PNG](../publication_by_field/deeponet_plasma/Te/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_Te.pdf) |
| p75 | `case_td030_precomputed_saved_0000__steady` | 0.7233 | [PNG](../publication_by_field/deeponet_plasma/Te/extrap/p75_case_td030_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/extrap/p75_case_td030_precomputed_saved_0000__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7636 | [PNG](../publication_by_field/deeponet_plasma/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/deeponet_plasma/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![deeponet_plasma extrap phi median](../publication_by_field/deeponet_plasma/phi/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_phi.png)](../publication_by_field/deeponet_plasma/phi/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6209 | [PNG](../publication_by_field/deeponet_plasma/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.6416 | [PNG](../publication_by_field/deeponet_plasma/phi/extrap/p25_case_td003_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/extrap/p25_case_td003_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.6557 | [PNG](../publication_by_field/deeponet_plasma/phi/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_phi.pdf) |
| p75 | `case_td030_precomputed_saved_0000__steady` | 0.6599 | [PNG](../publication_by_field/deeponet_plasma/phi/extrap/p75_case_td030_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/extrap/p75_case_td030_precomputed_saved_0000__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6783 | [PNG](../publication_by_field/deeponet_plasma/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/deeponet_plasma/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |

