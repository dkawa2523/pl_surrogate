# global_mlp: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/global_mlp`
- extrap validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/global_mlp`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.3782 | 0.3178 | 0.2567 | 0.0721 | 1.0432 |
| `ni` | 13 | 0.3723 | 0.3134 | 0.2519 | 0.0707 | 1.0322 |
| `Te` | 13 | 0.3820 | 0.3062 | 0.2343 | 0.1284 | 1.0429 |
| `phi` | 13 | 0.2070 | 0.1543 | 0.1611 | 0.0697 | 0.5890 |

### ne

[![global_mlp interp ne median](../publication_by_field/global_mlp/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/global_mlp/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0721 | [PNG](../publication_by_field/global_mlp/ne/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td003_pp0_5_gamma_007__steady` | 0.1666 | [PNG](../publication_by_field/global_mlp/ne/interp/p25_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/interp/p25_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.2029 | [PNG](../publication_by_field/global_mlp/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.4649 | [PNG](../publication_by_field/global_mlp/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 1.0432 | [PNG](../publication_by_field/global_mlp/ne/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ne.pdf) |

### ni

[![global_mlp interp ni median](../publication_by_field/global_mlp/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/global_mlp/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0707 | [PNG](../publication_by_field/global_mlp/ni/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td003_pp0_5_gamma_007__steady` | 0.1652 | [PNG](../publication_by_field/global_mlp/ni/interp/p25_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/interp/p25_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.2017 | [PNG](../publication_by_field/global_mlp/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.4538 | [PNG](../publication_by_field/global_mlp/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 1.0322 | [PNG](../publication_by_field/global_mlp/ni/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_ni.pdf) |

### Te

[![global_mlp interp Te median](../publication_by_field/global_mlp/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/global_mlp/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.1458 | [PNG](../publication_by_field/global_mlp/Te/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td003_pp0_5_gamma_007__steady` | 0.1323 | [PNG](../publication_by_field/global_mlp/Te/interp/p25_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/interp/p25_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.2343 | [PNG](../publication_by_field/global_mlp/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.9372 | [PNG](../publication_by_field/global_mlp/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.5067 | [PNG](../publication_by_field/global_mlp/Te/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_Te.pdf) |

### phi

[![global_mlp interp phi median](../publication_by_field/global_mlp/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/global_mlp/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.1148 | [PNG](../publication_by_field/global_mlp/phi/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td003_pp0_5_gamma_007__steady` | 0.0879 | [PNG](../publication_by_field/global_mlp/phi/interp/p25_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/interp/p25_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.1611 | [PNG](../publication_by_field/global_mlp/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.4578 | [PNG](../publication_by_field/global_mlp/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.pdf) |
| worst | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.2274 | [PNG](../publication_by_field/global_mlp/phi/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/interp/worst_case_td003_pa200_pp0_1_gamma_010__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7663 | 0.0569 | 0.7770 | 0.6379 | 0.8365 |
| `ni` | 24 | 0.7633 | 0.0575 | 0.7746 | 0.6335 | 0.8343 |
| `Te` | 24 | 0.7412 | 0.0393 | 0.7449 | 0.6449 | 0.8027 |
| `phi` | 24 | 0.6383 | 0.0283 | 0.6437 | 0.5698 | 0.6844 |

### ne

[![global_mlp extrap ne median](../publication_by_field/global_mlp/ne/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/global_mlp/ne/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6539 | [PNG](../publication_by_field/global_mlp/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_007__steady` | 0.7333 | [PNG](../publication_by_field/global_mlp/ne/extrap/p25_case_td030_pa050_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/extrap/p25_case_td030_pa050_pp0_5_gamma_007__steady_ne.pdf) |
| median | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.7700 | [PNG](../publication_by_field/global_mlp/ne/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.8065 | [PNG](../publication_by_field/global_mlp/ne/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_ne.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.8285 | [PNG](../publication_by_field/global_mlp/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_mlp/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![global_mlp extrap ni median](../publication_by_field/global_mlp/ni/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/global_mlp/ni/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6501 | [PNG](../publication_by_field/global_mlp/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_007__steady` | 0.7290 | [PNG](../publication_by_field/global_mlp/ni/extrap/p25_case_td030_pa050_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/extrap/p25_case_td030_pa050_pp0_5_gamma_007__steady_ni.pdf) |
| median | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.7655 | [PNG](../publication_by_field/global_mlp/ni/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.8044 | [PNG](../publication_by_field/global_mlp/ni/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_ni.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.8265 | [PNG](../publication_by_field/global_mlp/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_mlp/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![global_mlp extrap Te median](../publication_by_field/global_mlp/Te/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/global_mlp/Te/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6449 | [PNG](../publication_by_field/global_mlp/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_007__steady` | 0.7244 | [PNG](../publication_by_field/global_mlp/Te/extrap/p25_case_td030_pa050_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/extrap/p25_case_td030_pa050_pp0_5_gamma_007__steady_Te.pdf) |
| median | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.7453 | [PNG](../publication_by_field/global_mlp/Te/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.7714 | [PNG](../publication_by_field/global_mlp/Te/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_Te.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.8009 | [PNG](../publication_by_field/global_mlp/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_mlp/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![global_mlp extrap phi median](../publication_by_field/global_mlp/phi/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/global_mlp/phi/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5698 | [PNG](../publication_by_field/global_mlp/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_007__steady` | 0.6608 | [PNG](../publication_by_field/global_mlp/phi/extrap/p25_case_td030_pa050_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/extrap/p25_case_td030_pa050_pp0_5_gamma_007__steady_phi.pdf) |
| median | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.6736 | [PNG](../publication_by_field/global_mlp/phi/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/extrap/median_case_td030_pa050_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.6450 | [PNG](../publication_by_field/global_mlp/phi/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_phi.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.6602 | [PNG](../publication_by_field/global_mlp/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_mlp/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_phi.pdf) |

