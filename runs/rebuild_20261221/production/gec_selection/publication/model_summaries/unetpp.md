# unetpp: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/unetpp`
- extrap validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/unetpp`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0662 | 0.0247 | 0.0638 | 0.0365 | 0.1035 |
| `ni` | 13 | 0.0686 | 0.0273 | 0.0639 | 0.0367 | 0.1114 |
| `Te` | 13 | 0.0482 | 0.0127 | 0.0478 | 0.0342 | 0.0793 |
| `phi` | 13 | 0.0352 | 0.0061 | 0.0347 | 0.0276 | 0.0475 |

### ne

[![unetpp interp ne median](../publication_by_field/unetpp/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png)](../publication_by_field/unetpp/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0409 | [PNG](../publication_by_field/unetpp/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/unetpp/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0495 | [PNG](../publication_by_field/unetpp/ne/interp/p25_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unetpp/ne/interp/p25_case_td003_pp0_3_gamma_004__steady_ne.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0638 | [PNG](../publication_by_field/unetpp/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unetpp/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0890 | [PNG](../publication_by_field/unetpp/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unetpp/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.1035 | [PNG](../publication_by_field/unetpp/ne/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/unetpp/ne/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ne.pdf) |

### ni

[![unetpp interp ni median](../publication_by_field/unetpp/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png)](../publication_by_field/unetpp/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0415 | [PNG](../publication_by_field/unetpp/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/unetpp/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0515 | [PNG](../publication_by_field/unetpp/ni/interp/p25_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unetpp/ni/interp/p25_case_td003_pp0_3_gamma_004__steady_ni.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0639 | [PNG](../publication_by_field/unetpp/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unetpp/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0918 | [PNG](../publication_by_field/unetpp/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unetpp/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.1114 | [PNG](../publication_by_field/unetpp/ni/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/unetpp/ni/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ni.pdf) |

### Te

[![unetpp interp Te median](../publication_by_field/unetpp/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png)](../publication_by_field/unetpp/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0357 | [PNG](../publication_by_field/unetpp/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/unetpp/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0405 | [PNG](../publication_by_field/unetpp/Te/interp/p25_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unetpp/Te/interp/p25_case_td003_pp0_3_gamma_004__steady_Te.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0342 | [PNG](../publication_by_field/unetpp/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unetpp/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0492 | [PNG](../publication_by_field/unetpp/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unetpp/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0413 | [PNG](../publication_by_field/unetpp/Te/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/unetpp/Te/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_Te.pdf) |

### phi

[![unetpp interp phi median](../publication_by_field/unetpp/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png)](../publication_by_field/unetpp/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0296 | [PNG](../publication_by_field/unetpp/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/unetpp/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0316 | [PNG](../publication_by_field/unetpp/phi/interp/p25_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unetpp/phi/interp/p25_case_td003_pp0_3_gamma_004__steady_phi.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0359 | [PNG](../publication_by_field/unetpp/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unetpp/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0431 | [PNG](../publication_by_field/unetpp/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unetpp/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0380 | [PNG](../publication_by_field/unetpp/phi/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/unetpp/phi/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.4624 | 0.0568 | 0.4709 | 0.3648 | 0.5417 |
| `ni` | 24 | 0.4683 | 0.0542 | 0.4766 | 0.3768 | 0.5443 |
| `Te` | 24 | 0.6825 | 0.0518 | 0.6728 | 0.5984 | 0.7487 |
| `phi` | 24 | 0.5433 | 0.0346 | 0.5409 | 0.4799 | 0.6020 |

### ne

[![unetpp extrap ne median](../publication_by_field/unetpp/ne/extrap/median_case_td030_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/unetpp/ne/extrap/median_case_td030_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.3648 | [PNG](../publication_by_field/unetpp/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unetpp/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.4464 | [PNG](../publication_by_field/unetpp/ne/extrap/p25_case_td003_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unetpp/ne/extrap/p25_case_td003_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td030_pp0_5_gamma_004__steady` | 0.4747 | [PNG](../publication_by_field/unetpp/ne/extrap/median_case_td030_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unetpp/ne/extrap/median_case_td030_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.5068 | [PNG](../publication_by_field/unetpp/ne/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/unetpp/ne/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.5417 | [PNG](../publication_by_field/unetpp/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unetpp/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ne.pdf) |

### ni

[![unetpp extrap ni median](../publication_by_field/unetpp/ni/extrap/median_case_td030_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/unetpp/ni/extrap/median_case_td030_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.3768 | [PNG](../publication_by_field/unetpp/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unetpp/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.4542 | [PNG](../publication_by_field/unetpp/ni/extrap/p25_case_td003_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unetpp/ni/extrap/p25_case_td003_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td030_pp0_5_gamma_004__steady` | 0.4796 | [PNG](../publication_by_field/unetpp/ni/extrap/median_case_td030_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unetpp/ni/extrap/median_case_td030_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.5100 | [PNG](../publication_by_field/unetpp/ni/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/unetpp/ni/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.5443 | [PNG](../publication_by_field/unetpp/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unetpp/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ni.pdf) |

### Te

[![unetpp extrap Te median](../publication_by_field/unetpp/Te/extrap/median_case_td030_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/unetpp/Te/extrap/median_case_td030_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.5984 | [PNG](../publication_by_field/unetpp/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unetpp/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.6624 | [PNG](../publication_by_field/unetpp/Te/extrap/p25_case_td003_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unetpp/Te/extrap/p25_case_td003_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td030_pp0_5_gamma_004__steady` | 0.6728 | [PNG](../publication_by_field/unetpp/Te/extrap/median_case_td030_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unetpp/Te/extrap/median_case_td030_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.7384 | [PNG](../publication_by_field/unetpp/Te/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/unetpp/Te/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.7483 | [PNG](../publication_by_field/unetpp/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unetpp/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_Te.pdf) |

### phi

[![unetpp extrap phi median](../publication_by_field/unetpp/phi/extrap/median_case_td030_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/unetpp/phi/extrap/median_case_td030_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.4799 | [PNG](../publication_by_field/unetpp/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unetpp/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.5119 | [PNG](../publication_by_field/unetpp/phi/extrap/p25_case_td003_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unetpp/phi/extrap/p25_case_td003_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td030_pp0_5_gamma_004__steady` | 0.5467 | [PNG](../publication_by_field/unetpp/phi/extrap/median_case_td030_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unetpp/phi/extrap/median_case_td030_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.5728 | [PNG](../publication_by_field/unetpp/phi/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/unetpp/phi/extrap/p75_case_td016_pa200_pp0_5_gamma_007__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.6020 | [PNG](../publication_by_field/unetpp/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unetpp/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_phi.pdf) |

