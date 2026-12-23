# fno: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/fno`
- extrap validation winner, seed 413 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_413/n78/fno`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0441 | 0.0164 | 0.0416 | 0.0252 | 0.0716 |
| `ni` | 13 | 0.0437 | 0.0155 | 0.0420 | 0.0254 | 0.0681 |
| `Te` | 13 | 0.0564 | 0.0169 | 0.0548 | 0.0357 | 0.0911 |
| `phi` | 13 | 0.0309 | 0.0046 | 0.0309 | 0.0246 | 0.0421 |

### ne

[![fno interp ne median](../publication_by_field/fno/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/fno/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0252 | [PNG](../publication_by_field/fno/ne/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_ne.png) / [PDF](../publication_by_field/fno/ne/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_ne.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0402 | [PNG](../publication_by_field/fno/ne/interp/p25_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/fno/ne/interp/p25_case_td003_pp0_3_gamma_004__steady_ne.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0277 | [PNG](../publication_by_field/fno/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/fno/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0629 | [PNG](../publication_by_field/fno/ne/interp/p75_case_td016_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/fno/ne/interp/p75_case_td016_pp0_1_gamma_007__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0546 | [PNG](../publication_by_field/fno/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/fno/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.pdf) |

### ni

[![fno interp ni median](../publication_by_field/fno/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/fno/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0254 | [PNG](../publication_by_field/fno/ni/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_ni.png) / [PDF](../publication_by_field/fno/ni/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_ni.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0390 | [PNG](../publication_by_field/fno/ni/interp/p25_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/fno/ni/interp/p25_case_td003_pp0_3_gamma_004__steady_ni.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0259 | [PNG](../publication_by_field/fno/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/fno/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0567 | [PNG](../publication_by_field/fno/ni/interp/p75_case_td016_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/fno/ni/interp/p75_case_td016_pp0_1_gamma_007__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0557 | [PNG](../publication_by_field/fno/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/fno/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.pdf) |

### Te

[![fno interp Te median](../publication_by_field/fno/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/fno/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0477 | [PNG](../publication_by_field/fno/Te/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_Te.png) / [PDF](../publication_by_field/fno/Te/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_Te.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0357 | [PNG](../publication_by_field/fno/Te/interp/p25_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/fno/Te/interp/p25_case_td003_pp0_3_gamma_004__steady_Te.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0911 | [PNG](../publication_by_field/fno/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/fno/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0482 | [PNG](../publication_by_field/fno/Te/interp/p75_case_td016_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/fno/Te/interp/p75_case_td016_pp0_1_gamma_007__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0823 | [PNG](../publication_by_field/fno/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/fno/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.pdf) |

### phi

[![fno interp phi median](../publication_by_field/fno/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/fno/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0246 | [PNG](../publication_by_field/fno/phi/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_phi.png) / [PDF](../publication_by_field/fno/phi/interp/best_case_td016_pa200_pp0_3_gamma_010__steady_phi.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0266 | [PNG](../publication_by_field/fno/phi/interp/p25_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/fno/phi/interp/p25_case_td003_pp0_3_gamma_004__steady_phi.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0330 | [PNG](../publication_by_field/fno/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/fno/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0309 | [PNG](../publication_by_field/fno/phi/interp/p75_case_td016_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/fno/phi/interp/p75_case_td016_pp0_1_gamma_007__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0421 | [PNG](../publication_by_field/fno/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/fno/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7351 | 0.0109 | 0.7322 | 0.7167 | 0.7495 |
| `ni` | 24 | 0.7301 | 0.0126 | 0.7309 | 0.7091 | 0.7449 |
| `Te` | 24 | 0.7097 | 0.0331 | 0.7044 | 0.6545 | 0.7497 |
| `phi` | 24 | 0.5976 | 0.0148 | 0.6010 | 0.5711 | 0.6197 |

### ne

[![fno extrap ne median](../publication_by_field/fno/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)](../publication_by_field/fno/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.7241 | [PNG](../publication_by_field/fno/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/fno/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7477 | [PNG](../publication_by_field/fno/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/fno/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.7452 | [PNG](../publication_by_field/fno/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/fno/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7335 | [PNG](../publication_by_field/fno/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/fno/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7312 | [PNG](../publication_by_field/fno/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/fno/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![fno extrap ni median](../publication_by_field/fno/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)](../publication_by_field/fno/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.7103 | [PNG](../publication_by_field/fno/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/fno/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7405 | [PNG](../publication_by_field/fno/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/fno/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.7428 | [PNG](../publication_by_field/fno/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/fno/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7299 | [PNG](../publication_by_field/fno/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/fno/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7325 | [PNG](../publication_by_field/fno/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/fno/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![fno extrap Te median](../publication_by_field/fno/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)](../publication_by_field/fno/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6545 | [PNG](../publication_by_field/fno/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/fno/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.6975 | [PNG](../publication_by_field/fno/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/fno/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.7055 | [PNG](../publication_by_field/fno/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/fno/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7439 | [PNG](../publication_by_field/fno/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/fno/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7481 | [PNG](../publication_by_field/fno/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/fno/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![fno extrap phi median](../publication_by_field/fno/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)](../publication_by_field/fno/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5711 | [PNG](../publication_by_field/fno/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/fno/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.5817 | [PNG](../publication_by_field/fno/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/fno/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6032 | [PNG](../publication_by_field/fno/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/fno/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.6033 | [PNG](../publication_by_field/fno/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/fno/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6197 | [PNG](../publication_by_field/fno/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/fno/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |

