# global_resmlp: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/global_resmlp`
- extrap validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/global_resmlp`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0489 | 0.0607 | 0.0132 | 0.0044 | 0.1839 |
| `ni` | 13 | 0.0487 | 0.0599 | 0.0135 | 0.0045 | 0.1817 |
| `Te` | 13 | 0.0734 | 0.0559 | 0.0507 | 0.0103 | 0.2119 |
| `phi` | 13 | 0.0322 | 0.0219 | 0.0303 | 0.0050 | 0.0857 |

### ne

[![global_resmlp interp ne median](../publication_by_field/global_resmlp/ne/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_ne.png)](../publication_by_field/global_resmlp/ne/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0044 | [PNG](../publication_by_field/global_resmlp/ne/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0059 | [PNG](../publication_by_field/global_resmlp/ne/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_ne.pdf) |
| median | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0359 | [PNG](../publication_by_field/global_resmlp/ne/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0464 | [PNG](../publication_by_field/global_resmlp/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.pdf) |
| worst | `case_td016_pp0_1_gamma_007__steady` | 0.1839 | [PNG](../publication_by_field/global_resmlp/ne/interp/worst_case_td016_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/interp/worst_case_td016_pp0_1_gamma_007__steady_ne.pdf) |

### ni

[![global_resmlp interp ni median](../publication_by_field/global_resmlp/ni/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_ni.png)](../publication_by_field/global_resmlp/ni/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0045 | [PNG](../publication_by_field/global_resmlp/ni/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0064 | [PNG](../publication_by_field/global_resmlp/ni/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_ni.pdf) |
| median | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0361 | [PNG](../publication_by_field/global_resmlp/ni/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0457 | [PNG](../publication_by_field/global_resmlp/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.pdf) |
| worst | `case_td016_pp0_1_gamma_007__steady` | 0.1817 | [PNG](../publication_by_field/global_resmlp/ni/interp/worst_case_td016_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/interp/worst_case_td016_pp0_1_gamma_007__steady_ni.pdf) |

### Te

[![global_resmlp interp Te median](../publication_by_field/global_resmlp/Te/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_Te.png)](../publication_by_field/global_resmlp/Te/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0103 | [PNG](../publication_by_field/global_resmlp/Te/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0490 | [PNG](../publication_by_field/global_resmlp/Te/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_Te.pdf) |
| median | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0407 | [PNG](../publication_by_field/global_resmlp/Te/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.1513 | [PNG](../publication_by_field/global_resmlp/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.pdf) |
| worst | `case_td016_pp0_1_gamma_007__steady` | 0.2119 | [PNG](../publication_by_field/global_resmlp/Te/interp/worst_case_td016_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/interp/worst_case_td016_pp0_1_gamma_007__steady_Te.pdf) |

### phi

[![global_resmlp interp phi median](../publication_by_field/global_resmlp/phi/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_phi.png)](../publication_by_field/global_resmlp/phi/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0050 | [PNG](../publication_by_field/global_resmlp/phi/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/interp/best_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0238 | [PNG](../publication_by_field/global_resmlp/phi/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_phi.pdf) |
| median | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0166 | [PNG](../publication_by_field/global_resmlp/phi/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/interp/median_case_td030_pa050_pp0_1_gamma_007__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0487 | [PNG](../publication_by_field/global_resmlp/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.pdf) |
| worst | `case_td016_pp0_1_gamma_007__steady` | 0.0857 | [PNG](../publication_by_field/global_resmlp/phi/interp/worst_case_td016_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/interp/worst_case_td016_pp0_1_gamma_007__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7420 | 0.0273 | 0.7461 | 0.6993 | 0.7909 |
| `ni` | 24 | 0.7395 | 0.0267 | 0.7436 | 0.6977 | 0.7872 |
| `Te` | 24 | 0.7313 | 0.0325 | 0.7358 | 0.6600 | 0.7686 |
| `phi` | 24 | 0.5962 | 0.0296 | 0.5980 | 0.5440 | 0.6374 |

### ne

[![global_resmlp extrap ne median](../publication_by_field/global_resmlp/ne/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_ne.png)](../publication_by_field/global_resmlp/ne/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.7520 | [PNG](../publication_by_field/global_resmlp/ne/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.7032 | [PNG](../publication_by_field/global_resmlp/ne/extrap/p25_case_td016_pa200_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/extrap/p25_case_td016_pa200_pp0_5_gamma_007__steady_ne.pdf) |
| median | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7197 | [PNG](../publication_by_field/global_resmlp/ne/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.7335 | [PNG](../publication_by_field/global_resmlp/ne/extrap/p75_case_td030_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/extrap/p75_case_td030_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| worst | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.7909 | [PNG](../publication_by_field/global_resmlp/ne/extrap/worst_case_td030_pa050_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/global_resmlp/ne/extrap/worst_case_td030_pa050_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![global_resmlp extrap ni median](../publication_by_field/global_resmlp/ni/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_ni.png)](../publication_by_field/global_resmlp/ni/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.7488 | [PNG](../publication_by_field/global_resmlp/ni/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.7015 | [PNG](../publication_by_field/global_resmlp/ni/extrap/p25_case_td016_pa200_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/extrap/p25_case_td016_pa200_pp0_5_gamma_007__steady_ni.pdf) |
| median | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7179 | [PNG](../publication_by_field/global_resmlp/ni/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.7316 | [PNG](../publication_by_field/global_resmlp/ni/extrap/p75_case_td030_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/extrap/p75_case_td030_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| worst | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.7872 | [PNG](../publication_by_field/global_resmlp/ni/extrap/worst_case_td030_pa050_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/global_resmlp/ni/extrap/worst_case_td030_pa050_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![global_resmlp extrap Te median](../publication_by_field/global_resmlp/Te/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_Te.png)](../publication_by_field/global_resmlp/Te/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.6616 | [PNG](../publication_by_field/global_resmlp/Te/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.7517 | [PNG](../publication_by_field/global_resmlp/Te/extrap/p25_case_td016_pa200_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/extrap/p25_case_td016_pa200_pp0_5_gamma_007__steady_Te.pdf) |
| median | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7503 | [PNG](../publication_by_field/global_resmlp/Te/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.7631 | [PNG](../publication_by_field/global_resmlp/Te/extrap/p75_case_td030_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/extrap/p75_case_td030_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| worst | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.7580 | [PNG](../publication_by_field/global_resmlp/Te/extrap/worst_case_td030_pa050_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/global_resmlp/Te/extrap/worst_case_td030_pa050_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![global_resmlp extrap phi median](../publication_by_field/global_resmlp/phi/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_phi.png)](../publication_by_field/global_resmlp/phi/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_007__steady` | 0.5440 | [PNG](../publication_by_field/global_resmlp/phi/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/extrap/best_case_td003_pa050_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.6014 | [PNG](../publication_by_field/global_resmlp/phi/extrap/p25_case_td016_pa200_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/extrap/p25_case_td016_pa200_pp0_5_gamma_007__steady_phi.pdf) |
| median | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.6016 | [PNG](../publication_by_field/global_resmlp/phi/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/extrap/median_case_td016_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.6261 | [PNG](../publication_by_field/global_resmlp/phi/extrap/p75_case_td030_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/extrap/p75_case_td030_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| worst | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.6327 | [PNG](../publication_by_field/global_resmlp/phi/extrap/worst_case_td030_pa050_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/global_resmlp/phi/extrap/worst_case_td030_pa050_pp0_5_gamma_004__steady_phi.pdf) |

