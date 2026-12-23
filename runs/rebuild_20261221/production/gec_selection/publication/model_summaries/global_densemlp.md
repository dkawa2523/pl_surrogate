# global_densemlp: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 413 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_413/n78/global_densemlp`
- extrap validation winner, seed 413 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_413/n78/global_densemlp`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0438 | 0.0304 | 0.0322 | 0.0132 | 0.1059 |
| `ni` | 13 | 0.0432 | 0.0299 | 0.0321 | 0.0130 | 0.1042 |
| `Te` | 13 | 0.0543 | 0.0292 | 0.0468 | 0.0235 | 0.1249 |
| `phi` | 13 | 0.0305 | 0.0134 | 0.0302 | 0.0180 | 0.0666 |

### ne

[![global_densemlp interp ne median](../publication_by_field/global_densemlp/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/global_densemlp/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0132 | [PNG](../publication_by_field/global_densemlp/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_densemlp/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td016_pp0_1_gamma_007__steady` | 0.0202 | [PNG](../publication_by_field/global_densemlp/ne/interp/p25_case_td016_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_densemlp/ne/interp/p25_case_td016_pp0_1_gamma_007__steady_ne.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0322 | [PNG](../publication_by_field/global_densemlp/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_densemlp/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0731 | [PNG](../publication_by_field/global_densemlp/ne/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_densemlp/ne/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_ne.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0877 | [PNG](../publication_by_field/global_densemlp/ne/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ne.png) / [PDF](../publication_by_field/global_densemlp/ne/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ne.pdf) |

### ni

[![global_densemlp interp ni median](../publication_by_field/global_densemlp/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/global_densemlp/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0130 | [PNG](../publication_by_field/global_densemlp/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_densemlp/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td016_pp0_1_gamma_007__steady` | 0.0204 | [PNG](../publication_by_field/global_densemlp/ni/interp/p25_case_td016_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_densemlp/ni/interp/p25_case_td016_pp0_1_gamma_007__steady_ni.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0321 | [PNG](../publication_by_field/global_densemlp/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_densemlp/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0722 | [PNG](../publication_by_field/global_densemlp/ni/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_densemlp/ni/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_ni.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0860 | [PNG](../publication_by_field/global_densemlp/ni/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ni.png) / [PDF](../publication_by_field/global_densemlp/ni/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ni.pdf) |

### Te

[![global_densemlp interp Te median](../publication_by_field/global_densemlp/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/global_densemlp/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0235 | [PNG](../publication_by_field/global_densemlp/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_densemlp/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td016_pp0_1_gamma_007__steady` | 0.0483 | [PNG](../publication_by_field/global_densemlp/Te/interp/p25_case_td016_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_densemlp/Te/interp/p25_case_td016_pp0_1_gamma_007__steady_Te.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0421 | [PNG](../publication_by_field/global_densemlp/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_densemlp/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0358 | [PNG](../publication_by_field/global_densemlp/Te/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_densemlp/Te/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_Te.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.1249 | [PNG](../publication_by_field/global_densemlp/Te/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_Te.png) / [PDF](../publication_by_field/global_densemlp/Te/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_Te.pdf) |

### phi

[![global_densemlp interp phi median](../publication_by_field/global_densemlp/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/global_densemlp/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0186 | [PNG](../publication_by_field/global_densemlp/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_densemlp/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td016_pp0_1_gamma_007__steady` | 0.0222 | [PNG](../publication_by_field/global_densemlp/phi/interp/p25_case_td016_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_densemlp/phi/interp/p25_case_td016_pp0_1_gamma_007__steady_phi.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0331 | [PNG](../publication_by_field/global_densemlp/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_densemlp/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0266 | [PNG](../publication_by_field/global_densemlp/phi/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_densemlp/phi/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_phi.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0666 | [PNG](../publication_by_field/global_densemlp/phi/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_phi.png) / [PDF](../publication_by_field/global_densemlp/phi/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7502 | 0.0369 | 0.7545 | 0.6811 | 0.7957 |
| `ni` | 24 | 0.7473 | 0.0375 | 0.7515 | 0.6773 | 0.7934 |
| `Te` | 24 | 0.7292 | 0.0446 | 0.7394 | 0.6453 | 0.7926 |
| `phi` | 24 | 0.6287 | 0.0345 | 0.6365 | 0.5618 | 0.6756 |

### ne

[![global_densemlp extrap ne median](../publication_by_field/global_densemlp/ne/extrap/median_case_td016_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/global_densemlp/ne/extrap/median_case_td016_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.6811 | [PNG](../publication_by_field/global_densemlp/ne/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_densemlp/ne/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.7494 | [PNG](../publication_by_field/global_densemlp/ne/extrap/p25_case_td003_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_densemlp/ne/extrap/p25_case_td003_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td016_pp0_5_gamma_004__steady` | 0.7409 | [PNG](../publication_by_field/global_densemlp/ne/extrap/median_case_td016_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_densemlp/ne/extrap/median_case_td016_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.7902 | [PNG](../publication_by_field/global_densemlp/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_densemlp/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_007__steady_ne.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7957 | [PNG](../publication_by_field/global_densemlp/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/global_densemlp/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ne.pdf) |

### ni

[![global_densemlp extrap ni median](../publication_by_field/global_densemlp/ni/extrap/median_case_td016_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/global_densemlp/ni/extrap/median_case_td016_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.6773 | [PNG](../publication_by_field/global_densemlp/ni/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_densemlp/ni/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.7463 | [PNG](../publication_by_field/global_densemlp/ni/extrap/p25_case_td003_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_densemlp/ni/extrap/p25_case_td003_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td016_pp0_5_gamma_004__steady` | 0.7377 | [PNG](../publication_by_field/global_densemlp/ni/extrap/median_case_td016_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_densemlp/ni/extrap/median_case_td016_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.7879 | [PNG](../publication_by_field/global_densemlp/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_densemlp/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_007__steady_ni.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7934 | [PNG](../publication_by_field/global_densemlp/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/global_densemlp/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ni.pdf) |

### Te

[![global_densemlp extrap Te median](../publication_by_field/global_densemlp/Te/extrap/median_case_td016_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/global_densemlp/Te/extrap/median_case_td016_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.6482 | [PNG](../publication_by_field/global_densemlp/Te/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_densemlp/Te/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.7031 | [PNG](../publication_by_field/global_densemlp/Te/extrap/p25_case_td003_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_densemlp/Te/extrap/p25_case_td003_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td016_pp0_5_gamma_004__steady` | 0.7465 | [PNG](../publication_by_field/global_densemlp/Te/extrap/median_case_td016_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_densemlp/Te/extrap/median_case_td016_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.7588 | [PNG](../publication_by_field/global_densemlp/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_densemlp/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_007__steady_Te.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7926 | [PNG](../publication_by_field/global_densemlp/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/global_densemlp/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_Te.pdf) |

### phi

[![global_densemlp extrap phi median](../publication_by_field/global_densemlp/phi/extrap/median_case_td016_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/global_densemlp/phi/extrap/median_case_td016_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.5618 | [PNG](../publication_by_field/global_densemlp/phi/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_densemlp/phi/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.6004 | [PNG](../publication_by_field/global_densemlp/phi/extrap/p25_case_td003_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_densemlp/phi/extrap/p25_case_td003_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td016_pp0_5_gamma_004__steady` | 0.6453 | [PNG](../publication_by_field/global_densemlp/phi/extrap/median_case_td016_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_densemlp/phi/extrap/median_case_td016_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.6366 | [PNG](../publication_by_field/global_densemlp/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_densemlp/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_007__steady_phi.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.6753 | [PNG](../publication_by_field/global_densemlp/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/global_densemlp/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_phi.pdf) |

