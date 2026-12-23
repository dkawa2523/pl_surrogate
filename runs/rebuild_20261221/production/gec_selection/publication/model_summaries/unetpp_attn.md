# unetpp_attn: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/unetpp_attn`
- extrap validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/unetpp_attn`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0692 | 0.0304 | 0.0541 | 0.0360 | 0.1082 |
| `ni` | 13 | 0.0684 | 0.0284 | 0.0595 | 0.0347 | 0.1072 |
| `Te` | 13 | 0.0455 | 0.0103 | 0.0426 | 0.0357 | 0.0688 |
| `phi` | 13 | 0.0330 | 0.0051 | 0.0330 | 0.0271 | 0.0427 |

### ne

[![unetpp_attn interp ne median](../publication_by_field/unetpp_attn/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png)](../publication_by_field/unetpp_attn/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0369 | [PNG](../publication_by_field/unetpp_attn/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/unetpp_attn/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0468 | [PNG](../publication_by_field/unetpp_attn/ne/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unetpp_attn/ne/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0541 | [PNG](../publication_by_field/unetpp_attn/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unetpp_attn/ne/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0997 | [PNG](../publication_by_field/unetpp_attn/ne/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unetpp_attn/ne/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.1074 | [PNG](../publication_by_field/unetpp_attn/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unetpp_attn/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.pdf) |

### ni

[![unetpp_attn interp ni median](../publication_by_field/unetpp_attn/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png)](../publication_by_field/unetpp_attn/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0365 | [PNG](../publication_by_field/unetpp_attn/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/unetpp_attn/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0465 | [PNG](../publication_by_field/unetpp_attn/ni/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unetpp_attn/ni/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0570 | [PNG](../publication_by_field/unetpp_attn/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unetpp_attn/ni/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0987 | [PNG](../publication_by_field/unetpp_attn/ni/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unetpp_attn/ni/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0973 | [PNG](../publication_by_field/unetpp_attn/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unetpp_attn/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.pdf) |

### Te

[![unetpp_attn interp Te median](../publication_by_field/unetpp_attn/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png)](../publication_by_field/unetpp_attn/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0357 | [PNG](../publication_by_field/unetpp_attn/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/unetpp_attn/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0410 | [PNG](../publication_by_field/unetpp_attn/Te/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unetpp_attn/Te/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0358 | [PNG](../publication_by_field/unetpp_attn/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unetpp_attn/Te/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0452 | [PNG](../publication_by_field/unetpp_attn/Te/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unetpp_attn/Te/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0630 | [PNG](../publication_by_field/unetpp_attn/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unetpp_attn/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.pdf) |

### phi

[![unetpp_attn interp phi median](../publication_by_field/unetpp_attn/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png)](../publication_by_field/unetpp_attn/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0289 | [PNG](../publication_by_field/unetpp_attn/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/unetpp_attn/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0377 | [PNG](../publication_by_field/unetpp_attn/phi/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unetpp_attn/phi/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0337 | [PNG](../publication_by_field/unetpp_attn/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unetpp_attn/phi/interp/median_case_td003_pa050_pp0_3_gamma_010__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0346 | [PNG](../publication_by_field/unetpp_attn/phi/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unetpp_attn/phi/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0427 | [PNG](../publication_by_field/unetpp_attn/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unetpp_attn/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.5745 | 0.0369 | 0.5837 | 0.5067 | 0.6318 |
| `ni` | 24 | 0.5723 | 0.0389 | 0.5793 | 0.4992 | 0.6331 |
| `Te` | 24 | 0.6859 | 0.0571 | 0.6810 | 0.5813 | 0.7748 |
| `phi` | 24 | 0.5379 | 0.0508 | 0.5421 | 0.4452 | 0.6324 |

### ne

[![unetpp_attn extrap ne median](../publication_by_field/unetpp_attn/ne/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/unetpp_attn/ne/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.5067 | [PNG](../publication_by_field/unetpp_attn/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unetpp_attn/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_010__steady` | 0.5357 | [PNG](../publication_by_field/unetpp_attn/ne/extrap/p25_case_td030_pa050_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unetpp_attn/ne/extrap/p25_case_td030_pa050_pp0_5_gamma_010__steady_ne.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.5797 | [PNG](../publication_by_field/unetpp_attn/ne/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/unetpp_attn/ne/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td030_precomputed_saved_0000__steady` | 0.6088 | [PNG](../publication_by_field/unetpp_attn/ne/extrap/p75_case_td030_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/unetpp_attn/ne/extrap/p75_case_td030_precomputed_saved_0000__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.6318 | [PNG](../publication_by_field/unetpp_attn/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/unetpp_attn/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ne.pdf) |

### ni

[![unetpp_attn extrap ni median](../publication_by_field/unetpp_attn/ni/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/unetpp_attn/ni/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.4992 | [PNG](../publication_by_field/unetpp_attn/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unetpp_attn/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_010__steady` | 0.5343 | [PNG](../publication_by_field/unetpp_attn/ni/extrap/p25_case_td030_pa050_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unetpp_attn/ni/extrap/p25_case_td030_pa050_pp0_5_gamma_010__steady_ni.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.5775 | [PNG](../publication_by_field/unetpp_attn/ni/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/unetpp_attn/ni/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td030_precomputed_saved_0000__steady` | 0.6085 | [PNG](../publication_by_field/unetpp_attn/ni/extrap/p75_case_td030_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/unetpp_attn/ni/extrap/p75_case_td030_precomputed_saved_0000__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.6331 | [PNG](../publication_by_field/unetpp_attn/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/unetpp_attn/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ni.pdf) |

### Te

[![unetpp_attn extrap Te median](../publication_by_field/unetpp_attn/Te/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/unetpp_attn/Te/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.5813 | [PNG](../publication_by_field/unetpp_attn/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unetpp_attn/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_010__steady` | 0.6549 | [PNG](../publication_by_field/unetpp_attn/Te/extrap/p25_case_td030_pa050_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unetpp_attn/Te/extrap/p25_case_td030_pa050_pp0_5_gamma_010__steady_Te.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7235 | [PNG](../publication_by_field/unetpp_attn/Te/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/unetpp_attn/Te/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td030_precomputed_saved_0000__steady` | 0.7031 | [PNG](../publication_by_field/unetpp_attn/Te/extrap/p75_case_td030_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/unetpp_attn/Te/extrap/p75_case_td030_precomputed_saved_0000__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.7748 | [PNG](../publication_by_field/unetpp_attn/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/unetpp_attn/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_Te.pdf) |

### phi

[![unetpp_attn extrap phi median](../publication_by_field/unetpp_attn/phi/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/unetpp_attn/phi/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.4452 | [PNG](../publication_by_field/unetpp_attn/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unetpp_attn/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td030_pa050_pp0_5_gamma_010__steady` | 0.5369 | [PNG](../publication_by_field/unetpp_attn/phi/extrap/p25_case_td030_pa050_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unetpp_attn/phi/extrap/p25_case_td030_pa050_pp0_5_gamma_010__steady_phi.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.5472 | [PNG](../publication_by_field/unetpp_attn/phi/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/unetpp_attn/phi/extrap/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td030_precomputed_saved_0000__steady` | 0.5698 | [PNG](../publication_by_field/unetpp_attn/phi/extrap/p75_case_td030_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/unetpp_attn/phi/extrap/p75_case_td030_precomputed_saved_0000__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.6324 | [PNG](../publication_by_field/unetpp_attn/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/unetpp_attn/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_phi.pdf) |

