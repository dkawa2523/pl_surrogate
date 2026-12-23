# cno: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/cno`
- extrap validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/cno`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0424 | 0.0105 | 0.0401 | 0.0289 | 0.0599 |
| `ni` | 13 | 0.0428 | 0.0123 | 0.0377 | 0.0288 | 0.0615 |
| `Te` | 13 | 0.0428 | 0.0109 | 0.0416 | 0.0289 | 0.0660 |
| `phi` | 13 | 0.0241 | 0.0054 | 0.0230 | 0.0175 | 0.0324 |

### ne

[![cno interp ne median](../publication_by_field/cno/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/cno/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0308 | [PNG](../publication_by_field/cno/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/cno/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0398 | [PNG](../publication_by_field/cno/ne/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_ne.png) / [PDF](../publication_by_field/cno/ne/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_ne.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0401 | [PNG](../publication_by_field/cno/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0508 | [PNG](../publication_by_field/cno/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0599 | [PNG](../publication_by_field/cno/ne/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/cno/ne/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ne.pdf) |

### ni

[![cno interp ni median](../publication_by_field/cno/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/cno/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0288 | [PNG](../publication_by_field/cno/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/cno/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0353 | [PNG](../publication_by_field/cno/ni/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_ni.png) / [PDF](../publication_by_field/cno/ni/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_ni.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0377 | [PNG](../publication_by_field/cno/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0539 | [PNG](../publication_by_field/cno/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0615 | [PNG](../publication_by_field/cno/ni/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/cno/ni/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ni.pdf) |

### Te

[![cno interp Te median](../publication_by_field/cno/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/cno/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0322 | [PNG](../publication_by_field/cno/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/cno/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0306 | [PNG](../publication_by_field/cno/Te/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_Te.png) / [PDF](../publication_by_field/cno/Te/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_Te.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0423 | [PNG](../publication_by_field/cno/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0409 | [PNG](../publication_by_field/cno/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0416 | [PNG](../publication_by_field/cno/Te/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/cno/Te/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_Te.pdf) |

### phi

[![cno interp phi median](../publication_by_field/cno/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/cno/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0176 | [PNG](../publication_by_field/cno/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/cno/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0210 | [PNG](../publication_by_field/cno/phi/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_phi.png) / [PDF](../publication_by_field/cno/phi/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_phi.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0275 | [PNG](../publication_by_field/cno/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0288 | [PNG](../publication_by_field/cno/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0311 | [PNG](../publication_by_field/cno/phi/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/cno/phi/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.6510 | 0.0302 | 0.6547 | 0.5916 | 0.6904 |
| `ni` | 24 | 0.6469 | 0.0301 | 0.6509 | 0.5874 | 0.6859 |
| `Te` | 24 | 0.7457 | 0.0452 | 0.7418 | 0.6671 | 0.8140 |
| `phi` | 24 | 0.6300 | 0.0413 | 0.6296 | 0.5567 | 0.7046 |

### ne

[![cno extrap ne median](../publication_by_field/cno/ne/extrap/median_case_td030_pp0_5_gamma_007__steady_ne.png)](../publication_by_field/cno/ne/extrap/median_case_td030_pp0_5_gamma_007__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6002 | [PNG](../publication_by_field/cno/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.6485 | [PNG](../publication_by_field/cno/ne/extrap/p25_case_td003_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno/ne/extrap/p25_case_td003_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td030_pp0_5_gamma_007__steady` | 0.6455 | [PNG](../publication_by_field/cno/ne/extrap/median_case_td030_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/cno/ne/extrap/median_case_td030_pp0_5_gamma_007__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.6904 | [PNG](../publication_by_field/cno/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/cno/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6764 | [PNG](../publication_by_field/cno/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![cno extrap ni median](../publication_by_field/cno/ni/extrap/median_case_td030_pp0_5_gamma_007__steady_ni.png)](../publication_by_field/cno/ni/extrap/median_case_td030_pp0_5_gamma_007__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.5960 | [PNG](../publication_by_field/cno/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.6447 | [PNG](../publication_by_field/cno/ni/extrap/p25_case_td003_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno/ni/extrap/p25_case_td003_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td030_pp0_5_gamma_007__steady` | 0.6417 | [PNG](../publication_by_field/cno/ni/extrap/median_case_td030_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/cno/ni/extrap/median_case_td030_pp0_5_gamma_007__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.6859 | [PNG](../publication_by_field/cno/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/cno/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6716 | [PNG](../publication_by_field/cno/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![cno extrap Te median](../publication_by_field/cno/Te/extrap/median_case_td030_pp0_5_gamma_007__steady_Te.png)](../publication_by_field/cno/Te/extrap/median_case_td030_pp0_5_gamma_007__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6719 | [PNG](../publication_by_field/cno/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.7254 | [PNG](../publication_by_field/cno/Te/extrap/p25_case_td003_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno/Te/extrap/p25_case_td003_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td030_pp0_5_gamma_007__steady` | 0.7484 | [PNG](../publication_by_field/cno/Te/extrap/median_case_td030_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/cno/Te/extrap/median_case_td030_pp0_5_gamma_007__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7749 | [PNG](../publication_by_field/cno/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/cno/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.8140 | [PNG](../publication_by_field/cno/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![cno extrap phi median](../publication_by_field/cno/phi/extrap/median_case_td030_pp0_5_gamma_007__steady_phi.png)](../publication_by_field/cno/phi/extrap/median_case_td030_pp0_5_gamma_007__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.5647 | [PNG](../publication_by_field/cno/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.5966 | [PNG](../publication_by_field/cno/phi/extrap/p25_case_td003_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno/phi/extrap/p25_case_td003_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td030_pp0_5_gamma_007__steady` | 0.6434 | [PNG](../publication_by_field/cno/phi/extrap/median_case_td030_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/cno/phi/extrap/median_case_td030_pp0_5_gamma_007__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.6338 | [PNG](../publication_by_field/cno/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/cno/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7046 | [PNG](../publication_by_field/cno/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |

